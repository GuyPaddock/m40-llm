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
