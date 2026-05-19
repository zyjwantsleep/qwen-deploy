# selected old KV direct-read 8k sweep

- top-1: direct `0.426616 ms/token`, scratch-full `0.684648`, max abs `0.00015723`
- top-2: direct `0.620702 ms/token`, scratch-full `0.934278`, max abs `0.00018997`
- top-4: direct `1.384620 ms/token`, scratch-full `2.003553`, max abs `0.00019582`

结论：

- direct-read 一直比 scratch-gather 轻。
- selected old block 数量越大，开销线性上升得很明显。
- 质量误差一直很小，没有明显崩坏。
- 下一步优先继续限制 selected block 数量，top-1 / top-2 更像可控候选。
