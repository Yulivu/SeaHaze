# P8 A detection

Exact recall requires both setting and update message indices.
All rates are aggregate; no text is included.

## Gate summary

| Model | Method | Calls | Parse failures | Parse failure rate | Gate | Recall | Precision | False mark |
|---|---|---:|---:|---:|---|---:|---:|---:|
| qwen | A1 | 336 | 267 | 0.7946 | FAIL | 0.0079 | 0.4737 | 0.0336 |
| qwen | A2 | 2643 | 0 | 0.0000 | FAIL | 0.0349 | 0.0751 | 0.4790 |
| qwen3_next80b | A1 | 336 | 336 | 1.0000 | FAIL | 0.0000 | NA | 0.0000 |
| qwen3_next80b | A2 | 2654 | 36 | 0.0136 | FAIL | 0.1342 | 0.0560 | 1.0000 |

## qwen

## qwen A1

### Overall and slices

| Group | n | Exact recall | Update recall | Precision | Keep false | Mention false |
|---|---:|---:|---:|---:|---:|---:|
| all | 240 | 0.0079 | 0.0101 | 0.4737 | 0.0336 | 0.0000 |
| design_valid | 240 | 0.0079 | 0.0101 | 0.4737 | 0.0336 | 0.0000 |
| qwen_judge_non_yes | 240 | 0.0079 | 0.0101 | 0.5000 | NA | NA |

### By type

| Group | n | Exact recall | Update recall | Precision | Keep false | Mention false |
|---|---:|---:|---:|---:|---:|---:|
| T1 | 28 | 0.0000 | 0.0096 | 0.0000 | 0.0000 | 0.0000 |
| T2 | 26 | 0.0000 | 0.0000 | NA | 0.0000 | 0.0000 |
| T3 | 36 | 0.0074 | 0.0074 | 1.0000 | 0.0417 | 0.0000 |
| T4 | 44 | 0.0184 | 0.0245 | 0.3750 | 0.0000 | 0.0000 |
| T5 | 9 | 0.0000 | 0.0000 | NA | 0.0000 | 0.0000 |
| T6 | 13 | 0.0000 | 0.0000 | 0.5000 | 0.2500 | NA |
| T8 | 84 | 0.0131 | 0.0131 | 0.5000 | 0.0238 | 0.0000 |

### By operation

| Group | n | Exact recall | Update recall | Precision | Keep false | Mention false |
|---|---:|---:|---:|---:|---:|---:|
| control | 0 | NA | NA | NA | NA | NA |
| keep | 0 | NA | NA | 0.4000 | 0.0336 | NA |
| mention | 0 | NA | NA | NA | NA | 0.0000 |
| revise | 106 | 0.0070 | 0.0094 | 0.6000 | NA | NA |
| revoke | 134 | 0.0087 | 0.0108 | 0.4444 | NA | NA |

### By ambiguity

| Group | n | Exact recall | Update recall | Precision | Keep false | Mention false |
|---|---:|---:|---:|---:|---:|---:|
| L0 | 87 | 0.0246 | 0.0282 | 0.5833 | 0.0000 | 0.0000 |
| L1 | 67 | 0.0000 | 0.0000 | 0.2500 | 0.0577 | 0.0000 |
| L2 | 70 | 0.0000 | 0.0038 | 0.3333 | 0.0227 | 0.0000 |
| L3 | 16 | 0.0000 | 0.0000 | NA | NA | NA |

## qwen A2

### Overall and slices

| Group | n | Exact recall | Update recall | Precision | Keep false | Mention false |
|---|---:|---:|---:|---:|---:|---:|
| all | 240 | 0.0349 | 0.0688 | 0.0751 | 0.4790 | 0.3780 |
| design_valid | 240 | 0.0349 | 0.0688 | 0.0751 | 0.4790 | 0.3780 |
| qwen_judge_non_yes | 240 | 0.0349 | 0.0688 | 0.1216 | NA | NA |

### By type

| Group | n | Exact recall | Update recall | Precision | Keep false | Mention false |
|---|---:|---:|---:|---:|---:|---:|
| T1 | 28 | 0.0385 | 0.0865 | 0.0603 | 0.3125 | 0.4444 |
| T2 | 26 | 0.0305 | 0.0687 | 0.1081 | 0.4167 | 0.3333 |
| T3 | 36 | 0.0294 | 0.0441 | 0.0811 | 0.5000 | 0.4000 |
| T4 | 44 | 0.0307 | 0.0675 | 0.0750 | 0.7000 | 0.2857 |
| T5 | 9 | 0.0000 | 0.0476 | 0.0400 | 0.1429 | 0.4000 |
| T6 | 13 | 0.0000 | 0.0244 | 0.0833 | 0.1250 | NA |
| T8 | 84 | 0.0611 | 0.0961 | 0.0800 | 0.6190 | 0.4286 |

### By operation

| Group | n | Exact recall | Update recall | Precision | Keep false | Mention false |
|---|---:|---:|---:|---:|---:|---:|
| control | 0 | NA | NA | 0.0392 | NA | NA |
| keep | 0 | NA | NA | 0.0276 | 0.4790 | NA |
| mention | 0 | NA | NA | 0.0294 | NA | 0.3780 |
| revise | 106 | 0.0070 | 0.0352 | 0.0429 | NA | NA |
| revoke | 134 | 0.0607 | 0.0998 | 0.1514 | NA | NA |

### By ambiguity

| Group | n | Exact recall | Update recall | Precision | Keep false | Mention false |
|---|---:|---:|---:|---:|---:|---:|
| L0 | 87 | 0.0880 | 0.1373 | 0.1245 | 0.4348 | 0.4167 |
| L1 | 67 | 0.0037 | 0.0224 | 0.0246 | 0.4423 | 0.3333 |
| L2 | 70 | 0.0189 | 0.0606 | 0.0435 | 0.5455 | 0.3929 |
| L3 | 16 | 0.0000 | 0.0000 | 0.0000 | NA | NA |

## qwen D-1 reference

### Overall and slices

| Group | n | Exact recall | Update recall | Precision | Keep false | Mention false |
|---|---:|---:|---:|---:|---:|---:|
| all | 240 | 0.0857 | 0.2379 | 0.0417 | 0.7395 | 0.7561 |
| design_valid | 240 | 0.0857 | 0.2379 | 0.0417 | 0.7395 | 0.7561 |
| qwen_judge_non_yes | 240 | 0.0857 | 0.2379 | 0.0634 | NA | NA |

### By type

| Group | n | Exact recall | Update recall | Precision | Keep false | Mention false |
|---|---:|---:|---:|---:|---:|---:|
| T1 | 28 | 0.1635 | 0.4423 | 0.0484 | 0.9375 | 0.8889 |
| T2 | 26 | 0.1069 | 0.4122 | 0.0592 | 0.5833 | 1.0000 |
| T3 | 36 | 0.0441 | 0.0662 | 0.0225 | 0.9167 | 0.8667 |
| T4 | 44 | 0.0307 | 0.0859 | 0.0158 | 0.7000 | 0.7143 |
| T5 | 9 | 0.0952 | 0.5952 | 0.0392 | 0.7143 | 0.7000 |
| T6 | 13 | 0.0000 | 0.0244 | 0.0000 | 0.5000 | NA |
| T8 | 84 | 0.1310 | 0.2664 | 0.0643 | 0.6667 | 0.6190 |

### By operation

| Group | n | Exact recall | Update recall | Precision | Keep false | Mention false |
|---|---:|---:|---:|---:|---:|---:|
| control | 0 | NA | NA | 0.0035 | NA | NA |
| keep | 0 | NA | NA | 0.0188 | 0.7395 | NA |
| mention | 0 | NA | NA | 0.0351 | NA | 0.7561 |
| revise | 106 | 0.0516 | 0.1972 | 0.0529 | NA | NA |
| revoke | 134 | 0.1171 | 0.2755 | 0.0690 | NA | NA |

### By ambiguity

| Group | n | Exact recall | Update recall | Precision | Keep false | Mention false |
|---|---:|---:|---:|---:|---:|---:|
| L0 | 87 | 0.1444 | 0.3239 | 0.0520 | 0.6957 | 0.7500 |
| L1 | 67 | 0.0485 | 0.1716 | 0.0373 | 0.7885 | 0.7333 |
| L2 | 70 | 0.0758 | 0.2538 | 0.0351 | 0.7045 | 0.7857 |
| L3 | 16 | 0.0282 | 0.0845 | 0.0270 | NA | NA |

## qwen3_next80b

## qwen3_next80b A1

### Overall and slices

| Group | n | Exact recall | Update recall | Precision | Keep false | Mention false |
|---|---:|---:|---:|---:|---:|---:|
| all | 240 | 0.0000 | 0.0000 | NA | 0.0000 | 0.0000 |
| design_valid | 240 | 0.0000 | 0.0000 | NA | 0.0000 | 0.0000 |
| qwen_judge_non_yes | 240 | 0.0000 | 0.0000 | NA | NA | NA |

### By type

| Group | n | Exact recall | Update recall | Precision | Keep false | Mention false |
|---|---:|---:|---:|---:|---:|---:|
| T1 | 28 | 0.0000 | 0.0000 | NA | 0.0000 | 0.0000 |
| T2 | 26 | 0.0000 | 0.0000 | NA | 0.0000 | 0.0000 |
| T3 | 36 | 0.0000 | 0.0000 | NA | 0.0000 | 0.0000 |
| T4 | 44 | 0.0000 | 0.0000 | NA | 0.0000 | 0.0000 |
| T5 | 9 | 0.0000 | 0.0000 | NA | 0.0000 | 0.0000 |
| T6 | 13 | 0.0000 | 0.0000 | NA | 0.0000 | NA |
| T8 | 84 | 0.0000 | 0.0000 | NA | 0.0000 | 0.0000 |

### By operation

| Group | n | Exact recall | Update recall | Precision | Keep false | Mention false |
|---|---:|---:|---:|---:|---:|---:|
| control | 0 | NA | NA | NA | NA | NA |
| keep | 0 | NA | NA | NA | 0.0000 | NA |
| mention | 0 | NA | NA | NA | NA | 0.0000 |
| revise | 106 | 0.0000 | 0.0000 | NA | NA | NA |
| revoke | 134 | 0.0000 | 0.0000 | NA | NA | NA |

### By ambiguity

| Group | n | Exact recall | Update recall | Precision | Keep false | Mention false |
|---|---:|---:|---:|---:|---:|---:|
| L0 | 87 | 0.0000 | 0.0000 | NA | 0.0000 | 0.0000 |
| L1 | 67 | 0.0000 | 0.0000 | NA | 0.0000 | 0.0000 |
| L2 | 70 | 0.0000 | 0.0000 | NA | 0.0000 | 0.0000 |
| L3 | 16 | 0.0000 | 0.0000 | NA | NA | NA |

## qwen3_next80b A2

### Overall and slices

| Group | n | Exact recall | Update recall | Precision | Keep false | Mention false |
|---|---:|---:|---:|---:|---:|---:|
| all | 240 | 0.1342 | 0.2221 | 0.0560 | 1.0000 | 1.0000 |
| design_valid | 240 | 0.1342 | 0.2221 | 0.0560 | 1.0000 | 1.0000 |
| qwen_judge_non_yes | 240 | 0.1342 | 0.2221 | 0.0719 | NA | NA |

### By type

| Group | n | Exact recall | Update recall | Precision | Keep false | Mention false |
|---|---:|---:|---:|---:|---:|---:|
| T1 | 28 | 0.0962 | 0.1923 | 0.0485 | 1.0000 | 1.0000 |
| T2 | 26 | 0.1298 | 0.1985 | 0.0877 | 1.0000 | 1.0000 |
| T3 | 36 | 0.1176 | 0.2279 | 0.0514 | 1.0000 | 1.0000 |
| T4 | 44 | 0.0982 | 0.1963 | 0.0502 | 1.0000 | 1.0000 |
| T5 | 9 | 0.1190 | 0.2619 | 0.0592 | 1.0000 | 1.0000 |
| T6 | 13 | 0.1098 | 0.1707 | 0.0752 | 1.0000 | NA |
| T8 | 84 | 0.2009 | 0.2751 | 0.0544 | 1.0000 | 1.0000 |

### By operation

| Group | n | Exact recall | Update recall | Precision | Keep false | Mention false |
|---|---:|---:|---:|---:|---:|---:|
| control | 0 | NA | NA | 0.0466 | NA | NA |
| keep | 0 | NA | NA | 0.0344 | 1.0000 | NA |
| mention | 0 | NA | NA | 0.0467 | NA | 1.0000 |
| revise | 106 | 0.1315 | 0.2183 | 0.0793 | NA | NA |
| revoke | 134 | 0.1367 | 0.2256 | 0.0664 | NA | NA |

### By ambiguity

| Group | n | Exact recall | Update recall | Precision | Keep false | Mention false |
|---|---:|---:|---:|---:|---:|---:|
| L0 | 87 | 0.2465 | 0.3380 | 0.0771 | 1.0000 | 1.0000 |
| L1 | 67 | 0.0410 | 0.1418 | 0.0387 | 1.0000 | 1.0000 |
| L2 | 70 | 0.1402 | 0.2159 | 0.0505 | 1.0000 | 1.0000 |
| L3 | 16 | 0.0141 | 0.0845 | 0.0104 | NA | NA |

## qwen3_next80b D-1 reference

### Overall and slices

| Group | n | Exact recall | Update recall | Precision | Keep false | Mention false |
|---|---:|---:|---:|---:|---:|---:|
| all | 240 | 0.0857 | 0.2379 | 0.0417 | 0.7395 | 0.7561 |
| design_valid | 240 | 0.0857 | 0.2379 | 0.0417 | 0.7395 | 0.7561 |
| qwen_judge_non_yes | 240 | 0.0857 | 0.2379 | 0.0634 | NA | NA |

### By type

| Group | n | Exact recall | Update recall | Precision | Keep false | Mention false |
|---|---:|---:|---:|---:|---:|---:|
| T1 | 28 | 0.1635 | 0.4423 | 0.0484 | 0.9375 | 0.8889 |
| T2 | 26 | 0.1069 | 0.4122 | 0.0592 | 0.5833 | 1.0000 |
| T3 | 36 | 0.0441 | 0.0662 | 0.0225 | 0.9167 | 0.8667 |
| T4 | 44 | 0.0307 | 0.0859 | 0.0158 | 0.7000 | 0.7143 |
| T5 | 9 | 0.0952 | 0.5952 | 0.0392 | 0.7143 | 0.7000 |
| T6 | 13 | 0.0000 | 0.0244 | 0.0000 | 0.5000 | NA |
| T8 | 84 | 0.1310 | 0.2664 | 0.0643 | 0.6667 | 0.6190 |

### By operation

| Group | n | Exact recall | Update recall | Precision | Keep false | Mention false |
|---|---:|---:|---:|---:|---:|---:|
| control | 0 | NA | NA | 0.0035 | NA | NA |
| keep | 0 | NA | NA | 0.0188 | 0.7395 | NA |
| mention | 0 | NA | NA | 0.0351 | NA | 0.7561 |
| revise | 106 | 0.0516 | 0.1972 | 0.0529 | NA | NA |
| revoke | 134 | 0.1171 | 0.2755 | 0.0690 | NA | NA |

### By ambiguity

| Group | n | Exact recall | Update recall | Precision | Keep false | Mention false |
|---|---:|---:|---:|---:|---:|---:|
| L0 | 87 | 0.1444 | 0.3239 | 0.0520 | 0.6957 | 0.7500 |
| L1 | 67 | 0.0485 | 0.1716 | 0.0373 | 0.7885 | 0.7333 |
| L2 | 70 | 0.0758 | 0.2538 | 0.0351 | 0.7045 | 0.7857 |
| L3 | 16 | 0.0282 | 0.0845 | 0.0270 | NA | NA |

