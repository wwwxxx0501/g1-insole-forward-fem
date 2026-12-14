# YCB attribution and modifications

Yale-CMU-Berkeley (YCB) Object and Model Set, accessed 2026-12-10 from the public `ycb-benchmarks` S3 bucket.

Sources: [YCB project](https://www.ycbbenchmarks.com/), [dataset registry and CC BY 4.0 license declaration](https://registry.opendata.aws/ycb-benchmarks/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Credit: the YCB project contributors (dataset managed by Yale University and Berkeley). Published dimensions/masses are assigned nominal dataset values, not newly measured physical samples.

`scan_*` directories contain the official Google 16k surface transformed into millimetres and centered/oriented for the disclosed fixture. Bottle/mug topology repairs, attempted bounded decimation, and CoACD environment derivatives are individually recorded in manifest JSON. Uncertified decimation was rejected and repaired originals retained. No convex hull replaces the FEM surface.

`025_mug/` is a separately generated **synthetic_equivalent (not raw YCB scan)** with open cavity and handle, source-bbox scaling and explicit assigned nominal mass. Its identity-to-generated-original certificate is not a raw-YCB shape-fidelity claim. No endorsement by the YCB contributors is implied.

