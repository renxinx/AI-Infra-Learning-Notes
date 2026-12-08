# Dabbling in SGLang Omni Through the Lens of Inference Optimization

I've been spending some time learning about ML systems and inference engineering recently. As a regular SWE, I find this area interesting because a lot of the underlying engineering problems are familiar, but the context in which they occur is quite different. I know what caching, batching, and asynchronous execution are. But knowing these concepts doesn't necessarily mean I understand how to build an efficient inference engine. I also don't want to learn inference engineering by just memorizing a bunch of optimization techniques without understanding the problems that motivated them.

These are my reading notes from seven articles about SGLang Omni, along with some questions I had while reading and things I want to remember.

## 1. Codec, RVQ, Dual AR, and Thinker-Talker

[Original article](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/blob/main/transformers/omni/readme-en.md)

### What exactly is an audio token?

This was something I needed to figure out before I could understand the rest of the article. Text tokens are relatively easy to understand. Audio, on the other hand, is a continuous waveform. When people talk about an audio model generating tokens, what exactly are those tokens representing?

```text
Audio Waveform
      ↓
Audio Encoder
      ↓
Continuous Latent Representations
      ↓
Vector Quantization
      ↓
Discrete Codec Tokens
```

An audio encoder compresses the waveform into continuous latent representations. Vector Quantization (VQ) then maps those representations to discrete IDs using a learned codebook. The codebook contains vectors, and the quantizer finds the closest one to the input vector. But what if none of the vectors in the codebook represents the input particularly well?

That's where Residual Vector Quantization (RVQ) comes in.

### RVQ

I spent a while trying to understand where the residual comes from. I wasn't sure whether the residual itself was learned or whether it was something already stored in another codebook. It turns out the operation is fairly straightforward.

Suppose I want to represent 0.87:

| Codebook | Input | Selected value | Residual |
| --- | --- | --- | --- |
| 1 | 0.87 | 0.70 | 0.17 |
| 2 | 0.17 | 0.15 | 0.02 |
| 3 | 0.02 | 0.02 | 0.00 |

Obviously, real codebooks contain multidimensional vectors rather than individual numbers, but this example makes the mechanism easier to see. The residual is calculated on the fly. After selecting the closest vector from one codebook, subtract it from the input and pass whatever remains to the next quantization layer. The original representation can then be approximated by summing the selected vectors.

This explains why one audio frame can have multiple codec tokens. Each token identifies a different piece of the representation.

### Dual AR

Once I understood RVQ, the Dual AR architecture in Fish Audio S2-Pro started making more sense. If every audio frame contains multiple codec tokens, there are essentially two dimensions along which the model needs to generate information.

```text
             Frame 1   Frame 2   Frame 3
                 →         →         →
Codebook 0      c00       c10       c20    Slow AR
                 ↓         ↓         ↓
Codebook 1      c01       c11       c21
                 ↓         ↓         ↓    Fast AR
Codebook 2      c02       c12       c22
```

The Slow AR model handles generation across time. The Fast AR model generates the remaining codebook tokens within each frame. In S2-Pro, the Slow AR is a much larger model, while the Fast AR is a smaller Transformer.

Another interesting detail is the difference in their KV cache lifecycles:

- Slow AR needs to retain context across audio frames.
- Fast AR only needs the context necessary to complete the current frame, so its cache can be reset between frames.

I hadn't really thought about model architecture as a source of inference optimization before. Here, the model itself avoids running an expensive Transformer for every fine-grained acoustic prediction. Of course, there are still sequential dependencies within each frame. Reducing the amount of computation doesn't necessarily mean the resulting computation is easy to execute efficiently. This comes up again in the later articles.

### Thinker-Talker

```text
Multimodal Input
       ↓
    Thinker ─────────→ Text Output
       ↓
 Intermediate States
       ↓
    Talker
       ↕
      MTP
       ↓
  Codec Tokens
       ↓
    Vocoder
       ↓
  Audio Output
```

Qwen3-Omni separates multimodal understanding and speech generation into Thinker and Talker. Thinker processes the input and generates response content. Talker uses information from Thinker to generate speech representations. MTP (Multi-Token Prediction) generates additional codec tokens for each frame. I was initially trying to compare Dual AR with Thinker-Talker, but they're not really alternatives.

Dual AR is about generating audio tokens across time and codebook depth. Thinker-Talker is about separating understanding from speech synthesis. A model can have both kinds of separation. The main thing I got out of this article is that I probably need to spend more time understanding model architectures themselves. It's difficult to reason about an inference framework if I don't know what computation it's actually trying to schedule.

## 2. When SGLang OOMs, What Exactly Runs Out of Memory?

[Original article](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/blob/main/sglang/kvcache-code-walk-through/mem-fraction-static-en.md)

I had previously understood GPU memory consumption mostly in terms of model weights and KV cache. This is obviously an incomplete picture, especially when multiple model stages share a GPU.

### What occupies GPU memory?

| Component | Memory characteristics |
| --- | --- |
| Model weights | Persistent |
| KV cache | Preallocated pool, capacity managed by the scheduler |
| Activations | Intermediate computation |
| Temporary tensors | Dynamic runtime allocations |
| CUDA Graph buffers | Persistent execution buffers |
| Other model stages | Their own weights and runtime memory |

The configuration discussed in this article is `mem_fraction_static`. One thing worth remembering is that it doesn't mean the percentage of GPU memory assigned exclusively to KV cache. Model weights are part of the static budget too.

For example, assuming 80 GB of available memory and 30 GB of weights:

|  | Static fraction 0.8 | Static fraction 0.9 |
| --- | --- | --- |
| Model weights | 30 GB | 30 GB |
| KV cache | 34 GB | 42 GB |
| Dynamic headroom | 16 GB | 8 GB |

This is simplified. The actual calculation uses available memory measured before and after loading the model.

The approximate KV cache budget is:

```text
KV budget = Post - (1 - fraction) × Pre

Pre:  available memory before loading weights
Post: available memory after loading weights
```

What I find interesting is that increasing and decreasing the same configuration parameter can both be reasonable responses to an OOM. If the system cannot initialize a sufficiently large KV cache pool, increasing the fraction might help. But if temporary runtime allocations are failing, increasing it could make the problem worse. Also, exhausting the available slots in a preallocated KV cache pool is not the same thing as a CUDA allocation failure. The scheduler can potentially retract requests and reclaim their cache slots.

### The Qwen3-Omni example

The article discusses moving a Qwen3-Omni deployment from H200 to H100. Increasing the static fraction allowed Thinker to initialize, but it also left less memory for the audio and video encoders. Getting one component to start successfully didn't mean the entire pipeline could run successfully. There was another detail I found interesting: serving failures can show up as accuracy regressions during model evaluation.

If some requests fail because an encoder runs out of memory, the evaluation results might suggest that the model has become worse, even though the underlying model hasn't changed. This is something I can relate to from regular software engineering. A symptom observed at one layer of a system doesn't necessarily originate from that layer.

If I encounter an OOM in the future, I'd want to first figure out:

- Which component is failing?
- Is it failing during initialization or request execution?
- Is the problem an actual memory allocation failure or exhaustion of a managed memory pool?
- What else is running on the same device?

Only then does it make sense to decide which configuration to change.

## 3. Why SGLang Omni?

[Original article](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/blob/main/sglang/sglang-omni/why-sglang-omni-en.md)

After the first article, I had a better idea of how Omni models work. The next question was why they need a different inference framework. Initially, I thought the distinction was mainly about supporting additional modalities. But from a systems perspective, whether the output is text or audio is probably less important than how the computation is structured.

### Different execution patterns

A conventional LLM has a relatively straightforward generation loop.

```text
Prefill → Decode → Decode → Decode → ...
```

An Omni model might have several interconnected generation loops.

```text
Thinker AR Loop
       ↓
Talker AR Loop + MTP
       ↓
Vocoder
```

And these stages don't necessarily have the same bottleneck.

| Computation | Typical bottleneck |
| --- | --- |
| Large prefill operations | Compute |
| Autoregressive decode | Memory bandwidth |
| Small sequential GPU operations | Kernel launch overhead |
| Frequent cross-stage dependencies | Communication and synchronization |

These are general tendencies rather than fixed rules. Batch size, hardware, model architecture, and workload can change which resource becomes the bottleneck.

### Decoupling Thinker and Talker

Thinker and Talker can make progress asynchronously once sufficient conditioning information is available.

```text
Thinker: [T1][T2][T3][T4]
              ↓   ↓   ↓
Talker:      [A1][A2][A3][A4]
```

This is essentially a producer-consumer relationship. Thinker produces information that Talker consumes, and they don't necessarily need to execute in lockstep. Separate scheduling gives each stage more freedom to batch requests and manage its own execution.

### Why not also decouple Talker and MTP?

This was where I had to look more closely at the actual dependencies.

```text
Talker generates first codec token
                ↓
MTP completes the remaining tokens
                ↓
Completed frame conditions next Talker step
                ↓
Repeat
```

The next Talker step depends on the result of MTP. If the two components were independently scheduled, they would need to communicate and synchronize repeatedly within the generation loop. Here, separating the components would probably introduce more overhead than useful flexibility. It's worth noting that fusion in this context doesn't necessarily mean merging model weights or combining mathematical operations into a single kernel. It's primarily about execution and scheduling boundaries.

### Control plane and data plane

SGLang Omni also separates coordination messages from the actual tensor transfers.

| Control plane | Data plane |
| --- | --- |
| Request notifications | Hidden states |
| Scheduling signals | Intermediate tensors |
| Cancellation | Model outputs |
| ZMQ | CUDA IPC, NCCL, RDMA |

I like this design because the two kinds of communication have very different requirements. Sending a notification that data is ready is not the same problem as transferring a large tensor between devices.

### Some thoughts on system boundaries

Coming from software engineering, I'm fairly used to thinking of decoupling as a desirable property. It makes components easier to maintain and allows them to evolve independently. But a boundary isn't free. Every boundary potentially introduces communication, synchronization, serialization, and coordination. I think the interesting question is whether the components on either side of a boundary can actually do useful work independently.

If they can, decoupling may be beneficial. If they're constantly waiting for each other, it might just be adding complexity. This seems applicable to much more than inference frameworks.

## 4. Optimizing TTS Inference

[Original article](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/blob/main/sglang/sglang-omni/tts-optimization.md)

This article covers quite a few optimization techniques. I wanted to understand them in terms of what each one is actually saving rather than just remembering their names.

### The pipeline

```text
Reference Audio → Audio Encoder
                       ↓
Text ───────→ TTS Generation Engine
                       ↓
                  Codec Tokens
                       ↓
                    Vocoder
                       ↓
                 Audio Waveform
```

Higgs uses a delay pattern to stagger codebook generation across decoding steps. MOSS-TTS-Local uses a larger backbone for temporal generation and a smaller local Transformer for generating codec tokens within each frame. The latter reduces expensive backbone computation, but it also introduces a large number of small sequential GPU operations.

This is a nice example of how reducing FLOPs doesn't automatically translate into a proportional reduction in latency. The remaining operations still need to be scheduled and launched.

### Encoder caching

This one is relatively intuitive. If several requests use the same reference audio, why encode that audio repeatedly?

```text
Request A ─┐
Request B ─┼─ Same Reference Audio → Cached Encoding
Request C ─┘
```

An LRU cache allows the encoder result to be reused. It's different from prefix caching, which reuses attention KV states, but both are avoiding repeated computation. The harder part is making sure the cache key captures everything that affects the result.

### Why does batching affect numerical correctness?

I was curious about this because I would normally expect batching to be a performance optimization that doesn't change the result. Processing an input by itself versus processing it alongside other inputs should, mathematically, produce the same output. But changing tensor shapes can change which GPU kernels are selected and the order in which floating-point operations are performed.

For ordinary continuous outputs, a small numerical difference may not be particularly important. Vector quantization makes this more complicated. Imagine that a latent vector is almost equally close to two codebook entries. A small rounding difference could change which entry gets selected. The continuous difference might be tiny, but the resulting token ID is different.

This was one of the points where the codec knowledge from the first article became directly relevant to inference optimization. It also made me curious about how much numerical variation is acceptable in production inference. Identical token sequences and equivalent perceptual audio quality are not necessarily the same requirement.

### CUDA Graph

I knew that CUDA Graph reduces kernel launch overhead, but I wanted to understand how it works with a dynamic inference scheduler.

Without CUDA Graph:

```text
CPU Launch → Kernel A
CPU Launch → Kernel B
CPU Launch → Kernel C
```

With CUDA Graph:

```text
Graph Launch → [Kernel A → Kernel B → Kernel C]
```

Instead of repeatedly submitting individual operations, the CPU can replay a previously captured execution sequence. The complication is that graph replay generally requires stable memory addresses and execution paths, while inference requests are constantly entering and leaving the system. The implementation handles this using persistent buffers.

```text
Dynamic Request State
         ↓ Gather
Fixed-address GPU Buffers
         ↓ Graph Replay
Updated State
         ↓ Scatter
Request State Pool
```

The scheduler remains dynamic. The execution interface presented to CUDA Graph is relatively static. I still want to understand the lower-level implementation of CUDA Graph better, particularly what gets captured, how graph memory is managed, and how different batch shapes affect graph reuse.

### Async decode

```text
Synchronous:

GPU: [Step 1]         [Step 2]
CPU:         [Resolve]        [Resolve]

Asynchronous:

GPU: [Step 1][Step 2][Step 3]
CPU:         [Resolve 1][Resolve 2]
```

The idea is to overlap CPU-side result processing with subsequent GPU computation.

A few implementation details make this possible:

- Pinned host memory for asynchronous device-to-host transfers.
- Combining D2H transfers to reduce synchronization.
- Ping-pong buffers so the GPU doesn't overwrite a buffer while the CPU is still reading it.

The interesting part for me is that this introduces a state-management problem. The CPU might not yet have processed the information that a request has finished, while the GPU has already started another execution step. This feels very familiar from asynchronous software systems. Once components stop synchronizing after every operation, they no longer necessarily have the same view of the current state.

Some of the complexity removed from the execution path comes back in the form of lifecycle management.

### Streaming vocoder

I also spent some time figuring out stride, overlap, and holdback. If we want to return audio before the entire response has been generated, we need to decode partial sequences. But independently decoding each chunk can introduce discontinuities.

- Stride determines how much new information triggers another decoding operation.
- Overlap includes some previously processed context in the new decoding window.
- Holdback delays emitting trailing frames that aren't ready yet.

```text
Previous Audio | New Audio Frames | Holdback
          [Overlap + Current Window]
```

Overlap can be combined with crossfade to smooth transitions between chunks. Some models support native stateful streaming instead, retaining the decoder state and processing new frames incrementally. I had also been confusing audio duration with generation time. Generating three seconds of audio doesn't necessarily take three seconds.

Useful metrics:

| Metric | Meaning |
| --- | --- |
| QPS | Completed requests per second |
| RTF | Generation time / audio duration |
| TTFP | Time to first playable audio |
| E2E latency | Time until the request completes |

For example, an RTF of 0.2 means ten seconds of audio takes two seconds to generate. Streaming can improve TTFP without necessarily improving total throughput. It depends on how much additional decoding and coordination the streaming implementation introduces.

### What I'm keeping from this article

Caching avoids work. CUDA Graph reduces the overhead of submitting work. Async execution overlaps work. Batching amortizes costs across requests. Streaming changes when results become available. These distinctions are useful because otherwise it's easy to group everything under "inference optimization" without thinking about which part of the execution time is actually being reduced.

## 5. Refactoring TTS Serving

[Original article](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/blob/main/sglang/sglang-omni/tts-refactor.md)

This was probably one of the more approachable articles for me as a SWE. A lot of it concerns software architecture and lifecycle management rather than GPU-specific optimization.

### How generic should an inference framework be?

Different TTS models have different generation algorithms, but they all need some combination of scheduling, caching, state management, initialization, cancellation, and cleanup.

```text
Higgs Logic    MOSS Logic    Fish Logic
      \            |            /
       Shared Serving Infrastructure
```

The framework should ideally handle the common serving requirements without making assumptions about how every model generates audio.

Some of the abstractions introduced in the refactor include:

- `TtsEngineBuilder`
- `DeclarativeStateBase`
- `ReferenceEncodeService`
- `BatchVocoderBase`
- `StreamingVocoderBase`

I was particularly interested in the streaming vocoder abstraction because different models have quite different streaming mechanisms. How do you make that generic without ending up with something like this?

```py
if model_name == "higgs":
    decode_higgs()
elif model_name == "moss":
    decode_moss()
```

One approach is to let the model provide its own implementation of a common operation.

```py
class StreamingVocoder:
    def decode_chunk(self, request, codes):
        raise NotImplementedError
```

This is a simplified example, not the exact source code. The framework manages when to invoke `decode_chunk`, the request lifecycle, and the resulting output. The model provides the actual decoding implementation. It's ordinary polymorphism, but the example helped me understand what a useful abstraction boundary looks like in an inference framework.

### Three production bugs worth remembering

I found the bugs discussed in this article more interesting than the reduction in lines of code.

#### Incorrect prefix cache reuse

Two requests can have identical token IDs but different conditioning embeddings.

```text
Request A: Tokens X + Embeddings A
Request B: Tokens X + Embeddings B
```

In Fish S2-Pro, additional codebook information can affect the embeddings used by the model. If the prefix cache only considers the visible token IDs, it may incorrectly conclude that two requests have the same KV states. The fix involves including a fingerprint of the additional information in the cache identity through `Req.extra_key`. This made me think about cache keys a little differently. What I'm really claiming when I reuse a cached result is that the relevant computation would have produced an equivalent result.

Identical visible inputs are not sufficient if there are hidden dependencies.

#### Request resurrection after cancellation

Suppose a streaming request creates some decoder state. The request is canceled, and the framework cleans up its resources. But there's still a chunk somewhere in the pipeline that was generated before the cancellation. When that chunk arrives, the receiving stage sees a request ID that doesn't exist and creates a new session for it.

Now the canceled request has effectively been resurrected. Worse, the newly allocated resources may never be cleaned up because the cancellation signal has already been processed. The solution is to keep a tombstone for the terminated request and reject late messages associated with it. I like this example because it illustrates a subtle problem with asynchronous systems. Deleting state doesn't mean that all events associated with that state have disappeared.

#### Single-flight failure handling

```text
Request A ─┐
Request B ─┼─ One Reference Encoding Operation
Request C ─┘
```

Single-flight allows multiple requests to share one expensive computation. The happy path is simple. One request performs the encoding, and the others wait for its result. But what if the encoding operation fails?

If the implementation doesn't propagate the exception and clean up the in-flight entry, the other requests may wait indefinitely. Sharing computation also means sharing its failure behavior.

### Not everything needs to be abstracted

I was wondering why some optimizations were deliberately kept outside the common framework even though multiple models had similar implementations. The answer seems to be that performance optimizations can be very workload-sensitive. For example, batching reference encoding might be beneficial for one model but introduce additional overhead for another.

If we make that optimization part of the universal execution path, every model now has to accommodate an assumption that may not apply to it. I think there's a difference between noticing repeated code and identifying a genuine shared abstraction. Request cancellation and resource cleanup have relatively stable semantics across models. The most efficient way to batch a particular model's computation may not.

This is something I want to pay more attention to in my own code. Sometimes removing duplication makes the codebase smaller but makes future changes harder.

## 6. CPU Resources as a First-Class Citizen

[Original article](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/blob/main/sglang/sglang-omni/cpu-first-class-citizen.md)

I didn't expect CPU contention to be such a significant topic in GPU inference. The investigation started with unstable CI performance measurements. The same code could produce substantially different throughput results depending on what else was running on the machine.

### Why is the GPU waiting for the CPU?

Even when the model computation itself runs on the GPU, there's still quite a bit of work happening on the host. Request construction, preprocessing, scheduling, kernel launches, communication between stages, and result processing all consume CPU resources.

An illustrative execution timeline:

```text
GPU: [5 μs Work][------ 80 μs Waiting ------][Work]
CPU:            [Preparing Next Operation]
```

The GPU could be very fast at performing each operation while spending most of its time waiting for the CPU to provide more work. For speech models, especially short ASR requests, the CPU overhead per request can be significant relative to the GPU computation. ASR stands for automatic speech recognition.

### CPU contention without significant queueing

This was probably the most interesting technical detail for me. I used to associate CPU contention mainly with tasks waiting for CPU time.

```text
Queueing:

CPU execution: 50 ms
Waiting:       30 ms
Total:         80 ms
```

But there's another possibility.

```text
Execution slowdown:

Original CPU execution: 50 ms
Contended execution:    75 ms
```

In the second case, the task is receiving CPU time, but the work itself takes longer. The article observed per-request CPU consumption increasing from roughly 51–52 core-ms to 72–83 core-ms under interference, despite very low CPU PSI. PSI (Pressure Stall Information) measures time spent waiting for resources. It doesn't necessarily capture the fact that a task is making slower progress while actively executing.

This distinction matters when investigating performance. Looking only at queueing pressure could lead me to miss an entirely different kind of CPU bottleneck.

### SMT and CPU isolation

```text
Physical Core 0
    ├── Logical CPU 0
    └── Logical CPU 32
```

Two logical CPUs belonging to the same physical core share some underlying execution resources. Assigning two processes to different logical CPU IDs therefore doesn't guarantee that they're isolated from each other. This is where the topology-aware CPU allocator comes in.

### What does the allocator actually do?

I initially imagined that the allocator was somehow dynamically distributing CPU execution among competing requests. It's more about placement and resource isolation.

For example:

```text
16 Physical Cores
    ├── 5 Reserved for ASR Serving
    └── 11 Available for Other Workloads
```

The allocator identifies physical cores and their SMT siblings, then assigns CPU placement based on the requirements of the serving workload. One detail I didn't initially appreciate is that pinning a process to a set of cores isn't enough. If I pin the inference process to cores 0–4, other processes may still be allowed to run on those cores.

To achieve actual isolation, the competing processes also need to respect the resource boundary.

### More CPU cores don't necessarily mean more throughput

Another counterintuitive result was that restricting some workloads to fewer CPU cores barely affected their performance. If a critical execution path is serial, having more cores available doesn't automatically parallelize it.

CPU resources have several dimensions:

- Number of cores.
- Available CPU execution time.
- CPU frequency.
- Contention for physical execution resources.

They aren't interchangeable. This also explains why a CPU quota and a CPU affinity mask solve different problems.

### JIT compilation

I hadn't thought much about JIT compilation as a source of interference between inference workloads. FlashInfer may compile GPU kernels when compatible cached artifacts aren't available. The resulting kernels execute on the GPU, but the compilation process itself is CPU-intensive.

In the article, incompatible environments and incomplete prewarming caused some kernels to be repeatedly compiled in CI. One example involved a `fused_moe` kernel whose initial compilation took around 481 seconds, compared with roughly 1.4 seconds to load a compatible precompiled artifact. A compilation job running alongside an ASR benchmark could therefore distort the benchmark substantially, even though the ASR code itself hadn't changed.

This is a useful reminder that a CI performance regression isn't automatically a code regression.

### The production result

Under heavy contention, the allocator improved throughput by up to 3.54×. In a production-like environment without external contention, the average improvement was essentially zero. I actually find the second result more informative.

The allocator wasn't making the inference computation intrinsically faster. It was preventing unrelated workloads from making it slower. Once that interference was removed, there wasn't much performance left for the allocator to recover. For a dedicated production environment, reducing the actual CPU work required per request might be a more useful direction than introducing increasingly complicated CPU partitioning.

## 7. A Batch Size Debate

[Original article](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/blob/main/sglang/sglang-omni/batch-en.md)

This article took me a while to understand, partly because I was using the term "batch size" to refer to several different things.

### Which batch are we talking about?

| Concept | Meaning |
| --- | --- |
| Concurrency | Number of requests in flight |
| Scheduler batch | Number of ready requests collected together |
| GPU batch | Number of compatible requests computed together |

```text
Concurrency = 16

8 requests ready at Code2Wav
        ↓
Scheduler Batch = 8
        ↓
Internal Model Grouping
        ↓
GPU Batches = [4, 3, 1]
```

When the article talks about setting `max_batch_size=8`, it's referring to the outer scheduler batch, not necessarily the size of the tensors that will be processed together on the GPU.

### Code2Wav and reference audio

I first needed to understand what Code2Wav was doing. In MiniCPM-o, generated codec tokens are converted into acoustic features through Flow Matching, and a vocoder converts those features into a waveform. Reference audio conditions the voice of the generated speech.

The implementation groups requests according to reference audio identity. Requests with different reference audio can enter the same scheduler batch, but their internal computations are grouped separately. This is specific to the implementation being discussed. It doesn't mean that batching different reference audios together is fundamentally impossible.

### Why did reference-aware batching perform worse?

Suppose eight requests arrive:

```text
A, B, A, C, A, D, B, E
```

Each letter represents a different reference audio.

FIFO collects all eight requests, and Code2Wav splits them internally:

```text
[A, A, A]
[B, B]
[C]
[D]
[E]
```

Reference-aware batching tries to collect compatible requests at the scheduler level instead. I was confused about this for a while. If Code2Wav is going to split the batch by reference audio anyway, what's the point of collecting those requests together in the first place? I was thinking about batching purely from the GPU's perspective and overlooking the outer scheduling overhead.

Even if requests don't share the same GPU computation, collecting them together can still reduce the number of scheduler dispatches and result-handling operations.

In the mixed-reference workload:

| Policy | Mean scheduler batch | Throughput |
| --- | --- | --- |
| FIFO B8 | 7.13 | 5.652 req/s |
| Reference-aware B8 | 1.58 | 4.971 req/s |

The reference-aware scheduler produced much smaller batches because requests sharing the same reference were relatively rare. The number of outer execution calls increased considerably. When the experiment was repeated using a shared reference audio, the difference between the policies was much smaller.

So the distribution of reference audio identities matters quite a lot. It's not enough to know the configured batch size or even the total request concurrency.

### Early-emit

This was the part I found most counterintuitive. In the original implementation, Code2Wav waits for all internal groups to finish before returning the results. Early-emit returns each group as soon as it completes.

My first reaction was that this should improve latency. A request that has already finished shouldn't have to wait for unrelated requests. But the experiment produced the opposite result.

| Metric | Wait-all | Early-emit |
| --- | --- | --- |
| Throughput | 5.730 req/s | 4.729 req/s |
| Mean latency | 2.739 s | 3.291 s |
| GPU utilization | \~74% | \~89% |

The missing piece was the closed-loop workload. The client maintains a fixed number of in-flight requests. Every time a request finishes, the client sends another one.

```text
Code2Wav group finishes early
        ↓
Client submits replacement request
        ↓
New Thinker / Talker computation
        ↓
Existing Code2Wav groups still executing
        ↓
Potential competition for GPU resources
```

Thinker, Talker, and Code2Wav share the same GPU in this experiment. Returning a result earlier doesn't just affect that request. It can change when the next request enters the system. The authors suggested that cross-stage GPU contention could explain the regression. This is still a hypothesis rather than a conclusively established root cause. A GPU execution timeline would help verify it.

I want to understand this part better. In particular, I'd be interested in seeing whether the same result holds under an open-loop workload, where requests arrive independently of previous request completion.

### GPU utilization

The early-emit experiment is also a good reminder of the limitations of utilization as a metric. The GPU became busier, but throughput decreased and latency increased. I don't think I should interpret utilization as a direct measure of efficiency without understanding what work is keeping the device busy.

For this workload, the higher utilization clearly didn't translate into more completed requests.

### Some notes on benchmarking

There are a few experimental practices in this article that I want to remember. Warmup and repetition serve different purposes. Warmup initializes the system and removes some cold-start effects. Repetition helps estimate variability. Running 200 requests in a single benchmark isn't equivalent to independently running the benchmark 200 times. Requests in the same run share the same environment and influence one another.

Also, if normal run-to-run variation is around 5%, I probably shouldn't make a strong claim about an optimization that improves throughput by 3% based on one experiment. Hardware, CPU interference, request distribution, warmup configuration, and concurrency all matter. There was also a correctness issue involving WER (Word Error Rate) outliers for short sentences.

```text
WER = (Substitutions + Deletions + Insertions)
      / Number of reference words
```

For a four-word sentence, three errors already produce a WER of 75%. That doesn't mean the outlier should be ignored, but it does mean that aggregate metrics need to be investigated at the sample level. I'd want to compare the actual audio, ASR transcripts, and repeated outputs before concluding that batching caused a model-quality regression.

## Looking back

I started reading these articles mainly because I wanted to understand SGLang Omni and become more comfortable working on inference-related projects. What I didn't expect was how often I would end up revisiting concepts I already knew from everyday software engineering. The prefix cache bug is fundamentally about defining cache identity correctly. Request resurrection is about asynchronous lifecycle management. Single-flight failure handling is about coordination. CPU isolation is about shared resources. The batching experiments are about interactions between components and workload behavior.

None of these problems are exclusive to ML systems. What's different is that I need to understand another layer of computation before I can reason about them properly. For example, I can't really decide whether two model components should be independently scheduled without understanding their dependencies. I can't reason about the performance implications of batching without knowing what the model actually does with the batch.

I've also noticed that I tend to understand an optimization much better when I can identify exactly what cost it's reducing.

| Technique | What it attempts to reduce |
| --- | --- |
| Caching | Repeated computation |
| CUDA Graph | Kernel launch overhead |
| Async execution | Idle time and synchronization |
| Batching | Per-request fixed costs |
| Execution fusion | Cross-stage coordination |
| CPU isolation | External resource interference |
| Streaming | Time before useful output becomes available |

This is a more useful way for me to organize these concepts than simply keeping a list of inference optimization techniques. There are still quite a few gaps in my understanding. I want to spend more time on GPU kernel execution, memory access patterns, CUDA Graph internals, and how model-specific operations translate into actual GPU workloads. I also want to get more comfortable with profiling. Reading about an optimization and understanding the reasoning behind it is one thing. Looking at an unfamiliar execution trace and figuring out what is wrong is another.

That's probably the next step for me.

For future projects, the process I want to practice is roughly:

```text
Understand the workload and model
              ↓
Understand the execution path
              ↓
Profile and identify the bottleneck
              ↓
Form a hypothesis
              ↓
Implement and benchmark
              ↓
Check correctness and trade-offs
              ↓
Revisit the original assumptions
```

I don't expect this process to be particularly linear. Some of the experiments in these articles are good examples of having to go back and reconsider the original assumption after an optimization doesn't work. I think that's also what makes this area interesting. There are plenty of techniques to learn, but knowing more techniques doesn't automatically make someone better at deciding which ones to use. That's the part of inference engineering I want to get better at.