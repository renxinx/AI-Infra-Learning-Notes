# Reading Inference Engineering by Philip Kiely

My notes, questions, and reflections as I read the book [Inference Engineering by Philip Kiely](https://www.baseten.co/inference-engineering/book/).

## Chapter 0: Inference

### What are we optimizing?

Inference engineering concerns what happens after a model has been trained. Given an existing model, how do we serve it with reasonable latency, throughput, reliability, and cost? Something worth considering before getting into infrastructure optimization is model selection itself. A smaller model that meets the application's quality requirements might be a much better starting point than a larger model that requires extensive serving optimizations. There's little point in spending engineering effort optimizing a workload that doesn't need to exist in the first place.

### How to deploy a model

| Deployment | Characteristics |
| --- | --- |
| Shared inference | Requests are served through a shared endpoint, typically with usage-based pricing |
| Dedicated inference | GPU resources are allocated specifically to an application |

With dedicated deployments, GPU utilization becomes particularly important because you're paying for the allocated resources even when there are no requests. With shared inference, much of that resource-management responsibility belongs to the service provider.

I find it useful to look at inference engineering from three levels:

- **Runtime:** How efficiently the model executes on the available hardware.
- **Infrastructure:** How inference capacity is distributed, scaled, and managed.
- **Tooling:** How developers interact with and operate the serving system.

## Chapter 1: Prerequisites

### From a user prompt to generated tokens

```text
User Input
    ↓
Chat Template + Tokenization
    ↓
Input Token IDs
    ↓
Prefill
    ↓
KV Cache
    ↓
Autoregressive Decode
    ↓
Sampling + Detokenization
    ↓
Generated Response
```

The tokenizer converts text into token IDs according to the model's vocabulary. Those IDs are mapped to embeddings, which are numerical representations that the neural network can operate on. During prefill, the model processes the input sequence and constructs the KV cache. During decode, the model repeatedly predicts the next token, using the existing context and cached attention information. Reasoning models may generate a substantial intermediate reasoning sequence before producing their final response. From a serving perspective, those additional tokens still require computation and memory, even if the user doesn't see all of them.

### What happens when the model predicts a token?

The model produces logits, which represent scores for possible next tokens. A sampling strategy determines which token is selected.

| Parameter | Effect |
| --- | --- |
| Temperature | Changes how concentrated or dispersed the probability distribution is |
| Top-k | Restricts sampling to the k highest-scoring candidates |
| Top-p | Restricts sampling to a set of candidates covering a specified cumulative probability |

I also want to keep the distinction between architecture, weights, and model variants clear. Two models can share an architecture while having different parameter counts or learned weights. Fine-tuning modifies learned behavior, and methods such as LoRA can do this without retraining all of the original parameters.

## Chapter 2: Models

### Thinking about models as computation

I understand the individual mathematical operations used in neural networks, but I hadn't really connected them to what happens on the hardware. A model's weights, embeddings, and intermediate states are all numerical data. Matrix multiplication transforms these representations, and nonlinear activation functions allow the network to represent more complex relationships than a sequence of linear operations alone.

For a Transformer-based language model, the simplified execution path looks something like this:

```text
Token IDs
    ↓
Embeddings
    ↓
Transformer Blocks
    ↓
Language Modeling Head
    ↓
Logits
```

### Encoder, decoder, and attention

I needed to clarify the difference between encoder-only models such as BERT and decoder-only models such as GPT. An encoder builds contextual representations of its input. An autoregressive decoder generates new tokens based on the context it has already processed. Attention lets a token incorporate information from other relevant positions in the sequence. In causal language models, a token can only attend to itself and earlier tokens.

The KV cache stores the previously computed keys and values from attention. During decoding, we still need to compute attention for the new token, but we don't need to reconstruct the keys and values for every previous token at every step.

### Why is decode memory-bound?

The book gives an example where the arithmetic intensity of decoding is around 62 operations per byte, while the H100's corresponding hardware compute-to-bandwidth ratio is around 295 operations per byte. Arithmetic intensity measures how much computation is performed relative to the amount of data transferred.

```text
Workload arithmetic intensity = FLOPs / Bytes transferred

Hardware balance = Peak FLOPS / Memory bandwidth
```

In this example, 62 is considerably lower than 295, meaning the workload is constrained by how quickly data can be supplied rather than how quickly the GPU can perform arithmetic. My initial question was: why can't the GPU just sit idle? It can. But if the GPU spends much of its time waiting for data, we're paying for computational capacity that isn't being fully used. Increasing compute throughput alone wouldn't necessarily help because the bottleneck is somewhere else.

Batching can improve arithmetic intensity by allowing the same model weights to participate in computation for multiple requests. This is one reason decoding can benefit significantly from batching, although the exact bottleneck changes with batch size and context length. Prefill, on the other hand, processes many input tokens together and tends to make better use of matrix multiplication throughput.

### Why FlashAttention matters

Standard attention computation can produce large intermediate matrices. For full self-attention, the amount of computation during prefill generally grows quadratically with sequence length. FlashAttention reorganizes the calculation into blocks and uses fast on-chip memory to avoid materializing the entire attention matrix in high-bandwidth memory. What helped me understand this was separating the mathematical operation from its implementation. We don't necessarily need to change what attention calculates to make it considerably faster. Changing how intermediate data moves through the hardware can already make a significant difference.

## Chapter 3: Hardware

### Reading a GPU specification

Before reading this chapter, I mostly associated GPU performance with FLOPS and memory capacity. I hadn't paid enough attention to how memory bandwidth, numerical precision, and interconnect bandwidth affect the usefulness of that computational power.

| Resource | Why it matters |
| --- | --- |
| Compute throughput | How quickly mathematical operations can execute |
| Memory capacity | Whether weights, KV cache, and intermediate states fit |
| Memory bandwidth | How quickly the computation can access data |

FLOPS measures floating-point computation per second. However, advertised peak FLOPS may depend on the numerical precision and whether structured sparsity is enabled. With 2:4 structured sparsity, for example, hardware can exploit a particular pattern of zero values to reduce unnecessary multiplication. I need to be careful when comparing GPU specifications. A sparse FP8 performance figure isn't directly comparable to a dense BF16 performance figure.

### GPU compute and memory hierarchy

CUDA cores handle general arithmetic operations, while Tensor Cores are specialized for matrix-based computation. Special Function Units accelerate certain mathematical functions.

The memory hierarchy is equally important:

```text
Registers / On-chip Memory
          ↓
        L2 Cache
          ↓
         HBM
          ↓
      Host Memory
```

Memory closer to the execution units is generally faster but smaller. Large model weights and KV caches typically reside in GPU device memory, so efficient kernels need to make good use of the limited on-chip storage available to them. This helped me understand why tiling comes up so frequently in discussions about GPU kernels. Instead of repeatedly moving an entire large tensor through memory, we can work with smaller pieces that fit into faster storage.

### Communication between GPUs

| Technology | Typical role |
| --- | --- |
| NVLink | High-bandwidth communication between compatible GPUs |
| NVSwitch | Connects multiple GPUs through a switched NVLink fabric |
| InfiniBand | High-performance communication across servers |
| Ethernet | General-purpose networking, also used in distributed AI systems |

I previously thought of adding GPUs mainly as adding more compute and memory capacity. But distributed execution also introduces new dependencies. GPUs sometimes need to exchange intermediate results before they can continue computing. Whether adding another GPU actually improves latency depends partly on how much additional communication the parallelization strategy introduces.

### NVIDIA's ecosystem

I was curious why it is so difficult for other accelerator vendors to compete with NVIDIA. Hardware performance is only one part of the problem. CUDA, optimized libraries, compiler support, profiling tools, model compatibility, and existing distributed communication infrastructure all contribute to how usable an accelerator is. Even if another vendor builds hardware with competitive specifications, the software stack still needs to make that performance accessible to developers. Manufacturing, availability, and deployment capacity are separate challenges.

It also makes more sense to me now why software optimizations often target a particular GPU architecture. Hardware generations introduce different capabilities, and kernels need to be designed around those capabilities to take full advantage of them. FlashAttention 3, for instance, exploits Hopper-specific hardware features to overlap parts of data movement and computation more effectively.

### Apple Silicon and unified memory

I was also interested in why relatively large models can sometimes run locally on Apple Silicon. The CPU and GPU share a unified memory architecture, rather than having completely separate pools of system RAM and dedicated VRAM. This gives the GPU access to a relatively large memory pool. The catch is that fitting a model into memory and running it quickly are two different things. For memory-intensive workloads, bandwidth can remain a limiting factor compared with high-end datacenter GPUs.

## Chapter 4: Software

### How all the layers fit together

One thing I was initially confused about was the relationship between CUDA, PyTorch, GPU kernels, and inference engines.

```text
Inference Engines
vLLM / SGLang
        ↓
Deep Learning Frameworks and Libraries
PyTorch / CUDA Libraries
        ↓
GPU Kernels
        ↓
GPU Hardware
```

A GPU kernel is a function executed on the GPU. Writing efficient kernels involves thinking about parallel execution, memory access, synchronization, and hardware-specific capabilities. Libraries such as CUTLASS and its CuTe components provide building blocks for implementing optimized computations. PyTorch provides higher-level tensor operations that allow developers to describe models without manually writing kernels for every operation. Inference engines work at another level. They manage the execution of models in a serving environment, including request scheduling, batching, KV cache management, and distributed execution.

This hierarchy is simplified. An inference engine can bypass a high-level framework operation and invoke a custom kernel directly if that is more efficient.

### Kernel fusion

I initially didn't understand why launching two kernels consecutively could be inefficient if both of them perform useful work.

Consider a simple operation:

```python
y = x + 1
z = y * 4
```

If these operations execute as separate GPU kernels, the intermediate tensor `y` may need to be written to device memory and then read back by the second kernel.

```text
Separate kernels:

Read x → Add → Write y
Read y → Multiply → Write z

Fused kernel:

Read x → Add → Multiply → Write z
```

The arithmetic is essentially the same, but the second approach can reduce memory traffic and kernel launch overhead. Tools such as `torch.compile` can automatically perform certain compatible fusions. However, fusion isn't universally beneficial. A larger fused kernel could increase register pressure or reduce parallel execution efficiency.

### Model weights, graphs, and runtimes

Another question I had was why there are so many model formats and execution runtimes.

The easiest distinction for me is:

- **Weights:** The learned numerical parameters.
- **Model graph:** The operations to execute and their dependencies.
- **Runtime:** The software responsible for executing those operations.

Safetensors is primarily a format for storing tensors such as model weights. ONNX can represent both computational graphs and the parameters associated with them. ONNX Runtime provides execution capabilities across supported hardware platforms, while TensorRT specializes in optimizing execution on NVIDIA GPUs. Exporting models isn't always straightforward. A model may depend on specialized operations, dynamic behavior, or custom kernels that aren't supported in the destination runtime.

### Inference engines and distributed serving

SGLang and vLLM need to coordinate requests that arrive at different times, manage limited GPU memory, and decide which requests should execute together. At a larger deployment scale, another layer of coordination becomes necessary. NVIDIA Dynamo, for example, addresses distributed serving concerns such as request routing and coordination across inference workers. I find the distinction between local execution and distributed orchestration useful. A worker might execute a model very efficiently, while the overall serving system still performs poorly because requests are routed badly or capacity is unevenly distributed.

### Generality versus specialization

Supporting every model architecture and hardware configuration gives a framework greater flexibility, but it also limits some of the assumptions that an optimized implementation can make. For example, if we know tensor shapes and hardware characteristics in advance, we might be able to use more specialized kernels or preallocated execution buffers.

### Benchmarking and profiling

Benchmarking tells me how the system behaves under a particular workload. Profiling helps explain why it behaves that way. For example, a benchmark might show that throughput stops improving when concurrency increases. That doesn't tell me whether the limiting factor is GPU computation, memory bandwidth, KV cache capacity, CPU scheduling, or communication.

```text
Establish a benchmark
         ↓
Identify unexpected behavior
         ↓
Profile the execution path
         ↓
Form a hypothesis
         ↓
Implement a change
         ↓
Repeat the benchmark
```

## Chapter 5: Techniques

### Quantization

Quantization reduces the numerical precision used to represent parts of a model. A 70-billion-parameter model stored entirely in a 16-bit format requires approximately 140 GB just for its raw weights. Using an 8-bit representation would reduce that theoretical weight storage requirement to around 70 GB, before accounting for quantization metadata and other runtime allocations.

| Format | Exponent bits | Fraction bits | Sign bits |
| --- | --- | --- | --- |
| FP16 | 5 | 10 | 1 |
| BF16 | 8 | 7 | 1 |
| FP8 E4M3 | 4 | 3 | 1 |
| FP8 E5M2 | 5 | 2 | 1 |

BF16 has a wider numerical range than FP16, while FP16 has greater significand precision within its representable range. Quantization can reduce memory consumption and memory bandwidth requirements. On supported hardware, it can also improve computation throughput. The actual benefit depends on whether the execution kernels can efficiently operate on the quantized representation. Weights, activations, KV cache, and numerically sensitive operations don't necessarily need to use the same format. I'd evaluate output quality before assuming a particular quantization strategy is safe for a model.

### Speculative decoding

Ordinary autoregressive decoding has a sequential dependency: the next generated token depends on the tokens generated before it. Speculative decoding attempts to reduce the number of expensive target-model forward passes by proposing several candidate tokens and verifying them together.

```text
Draft model proposes: A B C D
                          ↓
Target model verifies candidates
                          ↓
Accepted prefix: A B C
                          ↓
Continue generation
```

What makes this interesting is that extra computation can actually speed up inference. Since decoding is often constrained by memory bandwidth, verifying several candidates together can be cheaper than repeatedly loading weights for individual decoding steps.

| Method | Candidate generation |
| --- | --- |
| Draft-target | Uses a separate, smaller model |
| Medusa | Uses additional prediction heads |
| EAGLE | Uses a lightweight predictor informed by model representations |
| N-gram | Finds matching patterns in previously observed tokens |

The optimization depends on how many draft tokens are accepted and how expensive it is to generate them. A poor draft model could spend a lot of computation proposing tokens that the target model immediately rejects. With an appropriate verification and sampling algorithm, speculative decoding can preserve the target model's output distribution. Speeding up generation doesn't inherently require accepting lower-quality predictions.

### Prefix caching

```text
Request 1: A B C D E
Request 2: A B C X Y
           └───┘
          Shared prefix
```

The second request can reuse the attention KV states for the common prefix instead of computing them again. I had previously associated caching mainly with storing final responses. Prefix caching operates at a much more useful level for model serving because the response can be completely different even when most of the input context is identical. This is particularly relevant for long system prompts, agents, code repositories, document analysis, and multi-turn conversations.

There's also a distributed systems aspect to this. If the cached prefix exists on one replica and the next request gets routed to a different replica, we might lose the benefit of caching. Request routing therefore needs to consider cache locality alongside load balancing.

### KV cache and GPU memory

A simplified estimate for an ordinary Transformer KV cache is:

```text
KV cache bytes ≈
2 × layers
  × KV heads
  × head dimension
  × cached tokens
  × bytes per element
```

The factor of two accounts for keys and values. Actual memory requirements vary with attention architecture, parallelism, allocation strategy, and cache precision. This helped me distinguish model weight memory from request-dependent memory. Model weights remain largely fixed while a model is loaded, but the amount of cache needed depends on the requests being served. One possible response to limited VRAM is to move less frequently accessed cache data to another memory tier.

```text
GPU VRAM
    ↓
CPU RAM
    ↓
Local SSD
    ↓
Remote Storage
```

Offloading increases effective cache capacity, but accessing or restoring cached information from slower storage introduces latency and transfer costs. The useful question is whether fetching an existing cache is cheaper than recomputing it.

### Model parallelism

I initially found the different parallelism strategies confusing because they all seemed to do the same thing: distribute a model across several GPUs.

| Strategy | Partition |
| --- | --- |
| Pipeline Parallelism (PP) | Transformer layers |
| Tensor Parallelism (TP) | Tensors and computations within layers |
| Expert Parallelism (EP) | Experts in a mixture-of-experts model |

With pipeline parallelism, one group of layers runs on one device and another group runs on another device. Intermediate activations need to move between stages. Tensor parallelism splits individual computations across devices and generally requires frequent communication to combine partial results. Expert parallelism distributes experts across devices. Tokens need to be routed to the devices hosting their selected experts, then the resulting representations need to be combined.

Each strategy introduces a different communication pattern. The right choice depends on the model architecture, available hardware, and whether we're optimizing for latency, throughput, or memory capacity.

### Prefill-decode disaggregation

```text
        Request
           ↓
     Prefill Workers
           ↓
     KV Cache Transfer
           ↓
      Decode Workers
           ↓
         Output
```

Prefill workers can be optimized for processing large input sequences. Decode workers can focus on generating tokens while efficiently managing memory bandwidth and cache capacity. Separating the two stages can also prevent a large prefill operation from interfering with the decoding of existing requests. However, the KV cache constructed during prefill must somehow become accessible to the decode worker. Moving a large cache across devices or machines introduces additional overhead.

I initially assumed that specialization would make disaggregation an obvious improvement. But if traffic is low, separating the workers could actually leave resources underutilized. The deployment also becomes more complicated because it needs coordination, routing, cache transfer, and independent capacity management. I would want to understand the input/output token distribution and traffic pattern before deciding whether disaggregation makes sense.

### Interactions between optimizations

Something I've noticed is that the techniques don't operate independently. Quantization changes memory consumption, which can affect achievable batch sizes. Batch sizes change computational intensity, which can change the bottleneck. Disaggregation introduces communication that may influence the value of caching.

## Chapter 6: Modalities

### Vision language models

```text
Image / Video → Vision Encoder
                      ↓
              Visual Representations
                      ↓
Text Input ───────→ Language Model
                      ↓
                 Text Response
```

Video can introduce particularly long input sequences because it contains spatial information across multiple time steps. This increases the importance of efficient attention computation and memory management.

### Context parallelism

Context parallelism was a new distinction for me. Instead of partitioning model weights, it partitions the sequence being processed.

```text
GPU 0: Context tokens 1–1024
GPU 1: Context tokens 1025–2048
GPU 2: Context tokens 2049–3072
GPU 3: Context tokens 3073–4096
```

Each device handles part of the context. Depending on the implementation, model weights may be replicated across devices. Attention still needs information from relevant tokens outside the local partition. Techniques such as Ring Attention coordinate the exchange of intermediate information so the computation can proceed across GPUs. This seems particularly useful when sequence length itself becomes the scaling problem rather than the size of the model weights.

### Embedding models

I initially found embedding models a little confusing because they produce vectors rather than generating text. An embedding model converts input into a numerical representation that can be used for operations such as similarity search or document retrieval.

```text
Document → Embedding Model → Vector

Query    → Embedding Model → Vector
                               ↓
                     Similarity Comparison
```

Both encoder-based models and models derived from decoder-only LLMs can be used to produce embeddings. From an infrastructure perspective, serving an embedding model doesn't necessarily require the same autoregressive decoding loop used for text generation.

### Speech and audio

ASR converts speech into text. Diarization identifies when different speakers are speaking. TTS generates speech from text. An ASR workload may consist of many short audio inputs, while a TTS model might generate audio incrementally and need to return playable chunks as soon as possible. This is something I want to explore further through SGLang Omni. Understanding audio tokenization, codec models, and vocoders should help me connect the model architecture to the serving framework's design.

### Image and video generation

Image and video generation often operate in compressed latent space. An image latent captures spatial information (X, Y), while video adds a temporal dimension (T). Many of these models repeatedly refine their latent representations through denoising rather than autoregressive decoding. Distillation can reduce inference costs by training a student model to approximate a teacher, potentially with fewer denoising steps. The performance metrics also change. Tokens per second might be meaningful for an LLM, but image generation is more naturally measured in terms of generation latency and images per unit time. Audio serving may care about time to first playable audio and real-time factor.

## Thoughts so far

A lot of what I already know as a SWE still applies: queues, caches, memory budgets, scheduling, and distributed coordination. What I'm missing is a deeper understanding of the computation underneath those abstractions.

I've started thinking about inference performance in terms of three budgets:

- **Memory:** What needs to be stored, where it lives, and how much capacity is available.
- **Execution time:** How long each operation takes and which operations are waiting for others.
- **Communication:** How much data needs to move between memory tiers, devices, and machines.

When an optimization is introduced, I want to understand which of these budgets it improves and whether it makes another one worse. I can now follow discussions about these topics much more easily, but I'd like to reach the point where I can independently investigate a performance problem instead of just understanding someone else's explanation of it.

*These notes are a work in progress.*
