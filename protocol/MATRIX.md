# Experiment matrix (protocol v1.0). Status: TODO / RUN (slug@acct) / DONE / FAIL

Common config: `_sources=<user>/arpm-databuild`, bs=8, ebs=8, n_train=16000, hours=11.5.
LoRA uses micro_bs=4.

## Gate
| id | job | status |
|---|---|---|
| G1 | zs qwen25vl7b (TotalSeg-RP) | DONE arpm-zs-qwen25 (MIRP+general missing → G1b) |
| G1b | zs qwen25vl7b mirp+general | RUN arpm-zs-qwen25-ext |
| G2 | probe qwen25vl7b layers 0,8,16,24 | RUN arpm-probe-qwen25 |
| G3 | MIRP official zs qwen25 / lingshu | DONE (RQ1 only; RQ2 path bug fixed) |

## Primary backbone: Qwen2.5-VL-7B
| id | method | seeds | status |
|---|---|---|---|
| P1 | arpm | 0 | RUN arpm-arpm-qwen25-s0 |
| P1 | arpm | 1 | RUN arpm-arpm-qwen25-s1 |
| P1 | arpm | 2 | TODO |
| P2 | lora r8 | 0 | RUN train arpm-lora8-qwen25-s0-tr → then eval job (train=0 init_adapter=lora_adapter, _sources=<train kernel>) |
| P2 | lora r8 | 1, 2 | TODO |
| P3 | lora r32 | 0 | TODO |
| P4 | lora_loc r8 | 0 | TODO (smoke OK; ~18 s/step → train-only job) |
| P5 | textcoord (oracle) | – | TODO |
| P6 | semsam | – | TODO (implemented) |
| P7 | agent (seg+rules) | 0 | TODO |

## Controls / ablations (Qwen2.5, seed 0)
| id | config | status |
|---|---|---|
| C1 | variant=mlp_frame | TODO |
| C2 | variant=implicit | TODO |
| C3 | variant=random | TODO |
| C4 | variant=oracle | TODO |
| C5 | w_ground=0 (no grounding loss) | TODO |
| C6 | n_train=1000 / 4000 (ARPM and LoRA r8) | TODO |

## Cross-backbone (seed 0)
| id | backbone | methods | status |
|---|---|---|---|
| X1 | lingshu7b | zs | RUN arpm-zs-lingshu |
| X2 | lingshu7b | arpm, lora r8 | TODO |
| X3 | internvl35_8b | zs, arpm, lora r8 | TODO |
