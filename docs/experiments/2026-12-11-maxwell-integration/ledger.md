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

## Long-context research on research/1211-long-context

| Revision | Purpose and source |
| --- | --- |
| 7cc4647876f223da184801e37c09bdd69ed128e6 | Published Phase B baseline and parent of this worktree. |
| 6f316696c7fa750086b935ab91486d541c61ee67 | Freeze the operator and model tests. Adapt 86e15affca6975a44689156cb584f2ff8918e9d1. |
| 10bac0da695fe554ef5cd74d35439a57e2653c18 | Replay CLI-only GPU samples without a server PID file and permit one build per invocation. |
| 1788e72d806e97d602f7f34419997c583278e77b | Share complete dots within one query head, retaining scalar order and extending fce893cd272b0e040071772839ae54ae0da7f889 dispatch. |
| 91dc51c0778642f7cc5bcf43dc6df7c43839242c | Run the historical inputs and paired reader from 412eb56f0fe2a598ef66e77d2190bc9ccf9090b4. |
| d3e99694eb9f97d92abaab703d3143435e57d260 | Generate the independent full-output scalar reference outside the censored timing cohort. |
