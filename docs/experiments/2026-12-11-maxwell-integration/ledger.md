# Integration commit ledger

The source revisions below are full Git object IDs in GuyPaddock/m40-llm.
The parent of the first change is fc67a2f705208a8e0515852b39ab11763c081657.
The source for the historical comparisons is the November consolidation
at 412eb56f0fe2a598ef66e77d2190bc9ccf9090b4.

| Integrated revision | Purpose and source |
| --- | --- |
| bceb1cdf3c7c585f8176e28bf4b789ab53bcbf09 | Validate GGUF sizes before upload. Adapted 541cec19c91fe5289d9645c0e16c08834b2be125 to separate layout checking from pointer binding. |
| 490d06d1cf35265c37a6c27caeddb07ad7107545 | Synchronize Q8 history scales from 75ed22f6d1a0ced788900349130b768a639fbece and e930d2109f7940804c2aa17f8f5fede83ae18fe1. Fixture from a898ac28004aaaad23924526e1eb3ce7afdd2079. The November assembly example stopped at the fixture and omitted the barriers. |
| fce893cd272b0e040071772839ae54ae0da7f889 | Align graph attention dispatch from 63ea66a2b5f83bf07ac1945b64554796343d6cfd and 5877729c9bfa7fdaa4d950729ec1f310936a0dbf. Extend cancellation and fallback checks. |
| 6e07a237bd6091c98aaf97cd72ab6eeccfaa6f6b | Iterate over Q8 embedding destinations for strict host Clippy. Independent rediscovery of the generate.rs change in 66b8a147354ed87321bd32bb76848aba7ccffef5. |
| b3e920f2198fcaf9676ca6d78296d78850c5121a | Remove unnecessary GGUF fixture allocations. Same repair as the test changes in 66b8a147354ed87321bd32bb76848aba7ccffef5. |
| 1cac94b60f2f3d5d1e656f74f9a025d3092f0b81 | Scope dense policies from fe48028579b3266ecafb4d9d6ae5b5a24f8d8a49 and e3450cfce8f840307d682370e8cc239067933216. Extend to independent layer and compressed fixtures. |
| 155d1f9fa90d5f1c2f165889db53f39af3d97d83 | Await toy readback from 86ee0346f2ef51fdc409401490615e81a616d5af. Also synchronize smoke checks and read actual layer output. |
| b4ce24a9825457f8d39118b6251ce11ff0b831f4 | Freeze foundation serving and regression protocol. Adapt the November serving harness at 412eb56f0fe2a598ef66e77d2190bc9ccf9090b4. |
| 7400938a070cfb288e4275001c40bfbe6585ccff | Freeze a higher resolution diagnostic after a one-poll median gap in dense readiness. |
| 3cdfd19b7c09a3d65f0f9d092221614806fe3a72 | Phase A evidence. Published and verified against origin, with main unchanged at fc67a2f705208a8e0515852b39ab11763c081657. |
| 8225f24e53417aa571e30f497d0aaecee2c16597 | Reject invalid dedicated heads before fallback. Main returned logits even for an unsupported F32 dedicated head. The Phase 4 head mapper still swallowed this error in the logits path. |
| 46f8af7c99bb6a8682d3b6dcf4ec0fdf103b9ac1 | Read actual host hidden values for vocabulary-first tied heads. Main and Phase 4 used a no-op device transfer stub. |
| 1bd3872452a8030c863817b7e52359e093d7f381 | Guard all projection ranks and the SwiGLU gate width. The main control admitted both malformed fixtures. No equivalent guard found in Phase 4. |
| 294e37cc0fd6e4e581b90fbbbca6261f204c28d0 | Port the CUDA-only server import from 56ed5b4a1e63552ed2cd46c27e5bfc586cb9b37a and the host Q8 iterator from 66b8a147354ed87321bd32bb76848aba7ccffef5. |
| 3447ba7bced862cf681bde8939cd0b31405e416c | Native Q8 kernels from 48c63332462e009964e891be1cabaf139e3b50f8. Original implementation 6f9e57311170a07f8326a28f07313ce9e5f86e91, block loop 1c18239d17ccfd348b7e0193896b4393f79b2a61, shared activation cc2ac21d0718ca0dd4818068211d5fdd80ed0371, decode 755dcab3397b21769319537047b4565569d0b3f9 and 39a3c98eca427bba34cb41d66dd51ec34b845275. |
| 91d7292983bf06d502789d5f2299e669d0f357f9 | Map and dispatch Q8 layers from 6f9e57311170a07f8326a28f07313ce9e5f86e91 with block accounting from 33891e8816a46110717f96dd6b12d101130d7370 and alias guards. |
| 725be5fa6433af4e30dc0624177c459078b9d67b | Derive token row width from metadata. Both main and Phase 4 indexed the second extent unconditionally in host generation. Share the checked row decoder across CLI and server. |
| eb2f99f109b942bffd470a0e3860a8e88660191a | Dedicated and tied Q8 heads from 616d628cf3f01cec84987bac5f9a2e7ac5bf06e1 and 6f9e57311170a07f8326a28f07313ce9e5f86e91. Test every logit in an asymmetric signed fixture. |
| ff6af7acd3a3a448c2985709d9e76d654d9aead5 | Bring 81948df80ceb9a66beea6a5d7feaa52fc52f1f1e forward from D. The native Qwen teardown exposed stale tracked weight bytes. Preserve profile free counts using the existing snapshot API. |
| 98d8031779a11092d7d41f815fb961bb3ea46ac1 | Native Qwen generation and trace checks adapted from 2f7b89aa5321d34b9f21ed04e76e912cd0e78deb and 616d628cf3f01cec84987bac5f9a2e7ac5bf06e1. Inspect 2f4d7ca7944b7f204c024a109455f5a2ddc9629c for the historical BOS difference and leave prompt semantics unchanged. |
| 3595748693ef93d48492db7c43d72aa038021678 | Native qualification protocol. Reuse November serving and measurement code at 412eb56f0fe2a598ef66e77d2190bc9ccf9090b4 and the prompt records from dd81f0501e099eb94fff5353ec0b62c03cb3ac9c. |
| 6d8f55204a6f84073a2799d9a77ec91ed33c6032 | Extend the GPU process attribution from 3cdfd19b7c09a3d65f0f9d092221614806fe3a72 to individual serving invocations. Add timestamps outside Qwen CLI timing. The original native build remains at 3595748693ef93d48492db7c43d72aa038021678. |
| a15884ab8845b5da7e69a5562f983d34e2c5b5bc | Document Q8_0 tensor and head admission, native FP32 reduction, KV independence and limits of the canary in README.md, docs/minimal_forward.md and AGENTS.md. |
| 7cc4647876f223da184801e37c09bdd69ed128e6 | Verified Phase B publication. C research and qualification began here. |
| 72a0b9939af7300a9a4a4d40e470dc84b10474eb | Opt-in long attention and regressions from 1788e72d806e97d602f7f34419997c583278e77b and 6f316696c7fa750086b935ab91486d541c61ee67. |
| b71ab2de7ec793354904edda8d6619a79791dbee | Reuse the complete historical Qwen state test from 91dc51c0778642f7cc5bcf43dc6df7c43839242c. Keep the scalar oracle d3e99694eb9f97d92abaab703d3143435e57d260 on the research branch. |
| 2d3c5a6abf66327513a15ee3c291547c5d577599 | Accept explicit predecessor and candidate binaries at a fixed KV policy for cumulative serving tests. |
| 8cd79fd6b2ca3be308963f97b687e94f2f4541fd | Require full short-state digests across the release matrix. Recheck behavior against 3595748693ef93d48492db7c43d72aa038021678. |
| 9ef774e5edd88c28d38462da1dc7a8ec25be6cc3 | Phase C publication and Phase D base. |
| b873ced9b25b1ea1bc511ff13c57380d501e968a | Lossless scale and code planes from 204330aea851bb6fb2fc920fb044f1118c74ecf1. |
| 7af73373149c66b61a20c23aeec9fa3905ff0de7 | Context-owned buffers from 664b21941df3402f2741c0b58e8758a64c098df0. |
| cd7b20bc0e127a268160fb5fb5d5a26d5d5e86c8 | Narrow d6d64a987c1a55415cfb4b7a8add2b34615f1554 to down. CUDA LoadedModel literals need the new default field. |
| e2228afbfb8ea11d094c4b806a26056c28f14fea | Whole-block projection and dispatch from 1975e9da1000776ec7e3e3b5cfae9260b020bfa7 and f44673485c1d0dd3fad0bd205dc6d6586eb5846d. |
| 54fe988839cf0be9f4e0e70b7d620bc87a8063bb | Guarded greedy reduction from 2bf98f69f1cb308da6c064fc39685b89e15ffda8. |
| 3a5ea3929b99660dd680faa340eaf52a7cda6d3d | Sampling opt-in from 4a2d7718756ff75b069f9a1c325f846f74aefc0e. |
| 9a28f8654c31f6f63c45304e485bf76c60d62513 | State and dispatch assertions from 053cc22d10fc0c31f366760a0ed20974bb37423c and db825c5ab63da63580427379027a79df01a2acfc. |
| 19a4407d1e55c749d24a2132ab942452bc1113ad | Paired runner from 029a2f4da6d56ee17caa7da8d187f636ad80d201. First matrix failed. |
| c54342409d26f9345efbaa89ffecd04ba98b6e25 | General upload readiness from ad217af2add49e09287b54a7e30464616faa65af. Reproduced on main. |
| 18895a778036dd9fca3f45572866da8f9b216c6c | Corrected cumulative run, separate raw evidence. |
| 6b8f0dc35982dac17dfb0c806514c4e1556593f0 | Pin upload exposure and repeat individual controls and long deadline. |
| 4dc4c441b66f9e9983e658b4697c19c045d519b9 | Record the corrected Phase D cumulative qualification, including matched native controls and early upload-exposure findings. |
| c9426a0d8d904dc1a2f57d636521f5145ae4576a | Phase D publication and Phase E base. |
| 3b5a97e3f8ada85e6b08a5fa4c8cd32a45a5e08b | Joint weight layout from 4644d561d0c9c19bab322cb53276c2f5c96eb874. |
| 1b6f2ef9ac070092b2aa1fe7ed73ee712d520470 | Exact CUDA gate/up and SwiGLU from 8a27df39f991bd9e07c6111a866907c43f0b3996. |
| 3e5221e73d47d69ed9cd8c1ae2b4591e5536a872 | Narrow a4a62927eee4e09b9fe194d718a6202c16839a02 to joint-only and reject duplicate storage. Exclude bace1b1c0da4f2c92a68702e194fa381449e8bd6 packed attention. |
| 1668b5a9e37d99199d9715a8047a4183167df850 | State and dispatch checks adapted from eb12c4d02311e57b7d4f838bae44f380cf9ed873 with sampling and stop assertions. |
| 3e5b850f3bbcad3c66dc305301206b6731b0294c | Cumulative qualification using c4f2a3fb1412aa7226aabd1066488f4756821f4f and c8afd7078a13754a12a8140bc2b03a43ab0e9ace. |
| aefeb5c77eb9132ce18b60855a4fb9549aea3964 | Retain the Phase E qualification, exact state, regression counts and evidence archive. |
| 097792435090291038d47c31b7f64dac12ca15d2 | Document joint-only loading, actual memory costs, flag dependencies and unchanged default dispatch. Published Phase E base for the independent verifier and HTTP studies. |
| 200cda057b834a665058e547c71f97a9455f4f00 | Port the [packed prefill softmax repair](prefill-fairness/packed-parity.md) from 875f06417555d0c6d578ab5f58013474f007ac65 and its focused evidence from e61a16eeb3cb9c3daa151ad956694fd88448deb1. Both cuBLAS modes passed the repeated CPU-reference comparison. |
| fc3dc0b4b0ad1b35e895431d0de4a3ac6fa64775 | Record which retained workloads used the affected packed prefill kernel and the scope of the previous checks. |
| ffae25c76f58015cba01b85adb13defe67c695f8 | Request-owned scheduler clocks and opt-in generation counts from 9fc03d1a848027b2520961eba4eb421d5aa30420. Default response shape is unchanged. |
| 4958e8ca1f766ce87084a87bb85198702c287182 | Carry forward the bounded dense scheduler from ce4aa13187a5f3cdec03aac9366df0c7be888775 and its lifecycle regressions. Leave the policy off by default. |
| 39c23cd0c02a048792e7ea979942945ee6738076 | Port the completed KV setup from d81eec7a9244e21a70edce79f3b51059c13b2f6e, adapted from cca45db1aeed6abc9a2c6e67084d16162fd0670e. Final cumulative runtime and test revision. |

## Research dispositions

| Research revision | Scope and disposition |
| --- | --- |
| 934b391b7f1bb5079316dbe04aeaef775da3f384 and 7ec5418adb70bfa320ba02fa4f04dbd831131e4d | Dense KV transactions and rollback, scoped to the isolated verification feature. The six exact fixtures passed in both CUDA builds. |
| 5998546c3677c0afc633d59d59c90a231985bdb7 and 8ae05d4739d57df8eb563327f6f7c2ab70813118 | Four-row joint gate/up and layer-major direct verification on the qualified Qwen geometry. |
| db6df6f9c7472bfc11895a98f0f26847d5f44baf and 6e24a09ae0b57030bee75f3baa9b0fa649f48841 | Two down projection schedules and the six-control operator matrix. |
| f86221ce807e01719c194597ada78e29345a44d2 and 40807f2b9dbd0e431ed4b3b3f7b100700c979526 | Whole-target parity and twelve-task real-model continuations. Both CUDA builds matched ordinary execution. |
| 5975fae51fbd2675324f20d8ab0b8b680491fd28 | [Verifier results](verification/results.md). Shared weights gained 1.54% over the fastest exact control, below the 5% admission gate. Retain the implementation on research and defer Phase G under its prerequisite. |
| 875f06417555d0c6d578ab5f58013474f007ac65 | [Packed prefill correction](prefill-fairness/packed-parity.md). Identical head64 inputs diverged within packed batches on pinned main and the December control. The read-before-reuse barrier passed the repeated CPU-reference tests and real TinyLlama first-token groups. The scoped repair is independent of the fairness experiment. |
| b07b687cd9d3c134a6d5170011b0ab680cd6e713 | [Dense fairness results](prefill-fairness/results.md). The 16-position policy passed the frozen overlap, latency, output and ownership gates. |
| 2af3ad34d7bccd1b1ea02defc886b2b84d329e32 | [KV first-append qualification](prefill-fairness/kv-initialization.md). Reproduced the constructor ordering defect on pinned main, then verified first-append and lifecycle cases on both cuBLAS builds. |

The verifier source stays on `research/1211-verification`. The
workspace at `integration-1211/f/source.bundle` retains its commits
with the Phase E integration base as the bundle prerequisite.

## Qualified research refs on origin

| Branch | Verified head |
| --- | --- |
| `research/1211-long-context` | `ea2713f3a9f1850a5a5755c9d294707604d937c8` |
| `research/1211-q8-preparation` | `dca4948104aaea0c307e8a731c9ed799fe81fb04` |
| `research/1211-q8-compound` | `c8afd7078a13754a12a8140bc2b03a43ab0e9ace` |
| `research/1211-prefill-fairness` | `b07b687cd9d3c134a6d5170011b0ab680cd6e713` |
| `research/1211-packed-prefill-parity` | `e61a16eeb3cb9c3daa151ad956694fd88448deb1` |
| `research/1211-kv-initialization` | `2af3ad34d7bccd1b1ea02defc886b2b84d329e32` |
