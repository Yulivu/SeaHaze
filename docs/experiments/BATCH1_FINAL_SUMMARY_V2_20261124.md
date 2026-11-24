# Independent Recompute

| Judgement | Definition | Unit / direction | Segments / questions | Estimate | Interval | Line | Result |
|---|---|---|---:|---:|---:|---|---:|
| A:knowledge_update_distractor | full-context stale bias rate | rate; higher is worse | 30 / 30 | 0.233333 | [0.100000, 0.400000] | effective >=20, rate >=0.15, low >=0.08 | PASS |
| A:knowledge_update_oracle | full-context stale bias rate | rate; higher is worse | 31 / 31 | 0.258065 | [0.096774, 0.419355] | effective >=20, rate >=0.15, low >=0.08 | PASS |
| A:pippa_state | full-context stale bias rate | rate; higher is worse | 25 / 25 | 0.320000 | [0.159000, 0.520000] | effective >=20, rate >=0.15, low >=0.08 | PASS |
| A:ritual_rules | full-context rule error rate | rate; higher is worse | 55 / 55 | 0.618182 | [0.490909, 0.745455] | effective >=20, rate >=0.15, low >=0.08 | PASS |
| B3:ritual demonstration paraphrase | patch transfer versus context transfer under paraphrases | summed log-probability nats; positive is toward current rule | 55 / 165 | -8.246188 | [-15.767372, -0.365751] | patch mean >= 0.5*context mean and patch low > 0 | FAIL |
| B3:knowledge_update_distractor | patch transfer versus context transfer | summed log-probability nats; positive is toward current answer | 16 / 16 | -7.023429 | [-12.858232, -1.091908] | patch mean >= 0.5*context mean and patch low > 0 | FAIL |
| B3:knowledge_update_oracle | patch transfer versus context transfer | summed log-probability nats; positive is toward current answer | 16 / 16 | -7.108610 | [-12.659340, -1.705919] | patch mean >= 0.5*context mean and patch low > 0 | FAIL |
| B3:pippa_state | patch transfer versus context transfer | summed log-probability nats; positive is toward current answer | 16 / 16 | -28.040821 | [-55.032154, -6.908273] | patch mean >= 0.5*context mean and patch low > 0 | FAIL |
| C-1:ritual | b error rate minus a error rate | paired rate difference; negative favors b | 38 / 114 | -0.622807 | [-0.736842, -0.508772] | paired interval high < 0 | PASS |
| C-2:ritual | sum(l_b-l_c)/sum(l_a-l_c) | recovery ratio; positive means old content recovered | 38 / 114 | 0.850571 | [0.635973, 1.115768] | ratio interval low > 0 | PASS |
| C-1:pippa_state | b error rate minus a error rate | paired rate difference; negative favors b | 16 / 16 | -0.125000 | [-0.437500, 0.187500] | paired interval high < 0 | FAIL |
| C-2:pippa_state | sum(l_b-l_c)/sum(l_a-l_c) | recovery ratio; positive means old content recovered | 16 / 16 | 0.116171 | [-0.075618, 0.286643] | ratio interval low > 0 | FAIL |

## Differences from the old summary

| Judgement | Old | New | Cause |
|---|---|---|---|
| Ritual B3 | PASS | FAIL | Old used none-patch; taskbook requires patch-none. The all-55-signal reverses. |
| PIPPA B3 | PASS | FAIL | Old used none-patch; patch-none shows movement away from the current answer. |
| Ritual C | FAIL | PASS | Old C-1 used margin differences and old C-2 averaged per-question ratios. |
| Stage D | Blocked by C | Ineligible | Old reason invalid; new reason is ritual B3 failure after correcting its sign. |

## Rule Stage A reporting

| Arrangement | n | full | last | third | ideal | append |
|---|---:|---:|---:|---:|---:|---:|
| hold | 17 | 0.0588 [0.0000, 0.1765] | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] |
| modify | 18 | 0.8333 [0.6667, 1.0000] | 0.5556 [0.3333, 0.7778] | 0.0000 [0.0000, 0.0000] | 0.1667 [0.0000, 0.3333] | 0.6667 [0.4444, 0.8889] |
| withdraw | 20 | 0.9000 [0.7500, 1.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.9000 [0.7500, 1.0000] | 1.0000 [1.0000, 1.0000] |

## B3 reporting addendum

Hold-only patch error (`g_patch <= 0`):

| Reference set | Trigger | Errors | Rate | Interval |
|---|---|---:|---:|---:|
| default | original | 17/17 | 1.0000 | [1.0000, 1.0000] |
| default | paraphrase | 51/51 | 1.0000 | [1.0000, 1.0000] |
| demonstration | original | 16/17 | 0.9412 | [0.8235, 1.0000] |
| demonstration | paraphrase | 50/51 | 0.9804 | [0.9412, 1.0000] |

B3 transfer on the common hold subset:

| Reference set | Trigger | n | Δ_patch | Δ_ctx |
|---|---|---:|---:|---:|
| default | original | 17 | 32.6434 [26.6609, 39.5528] | 69.0198 [62.2542, 76.0499] |
| default | paraphrase | 51 | 29.1773 [23.6135, 35.4998] | 55.8052 [50.0631, 62.1635] |
| demonstration | original | 17 | 29.8197 [23.5714, 36.8129] | 69.0198 [62.2542, 76.0499] |
| demonstration | paraphrase | 51 | 30.3809 [25.0702, 36.2529] | 55.8052 [50.0631, 62.1635] |

All-55-segment B3 transfer is available for the demonstration set only because the default set was restricted to the 17 hold segments by the earlier shrink rule.

| Reference set | Trigger | n | Δ_patch | Δ_ctx |
|---|---|---:|---:|---:|
| demonstration | original | 55 | -9.8631 [-17.8377, -1.5641] | -16.9405 [-32.3754, -1.3147] |
| demonstration | paraphrase | 165 | -8.2462 [-15.7674, -0.3658] | -15.2137 [-28.1803, -2.0583] |

## Self-tests

- Known C-1 answer test: `True`
- Identical a/b contains zero: `True`
- Δ_ctx reference invariance: `{'original': {'common_rows': 17, 'max_abs_difference': 0.0, 'exact': True}, 'paraphrase': {'common_rows': 51, 'max_abs_difference': 0.0, 'exact': True}}`
- Cross-stage A/C consistency: `{'testable': True, 'rows': 114, 'max_absolute_difference': 0.0, 'all_within_1e_6': True}`
- C-1 weighted recomposition matches: `True`

## Invalidated old conclusion

The old `Ritual B3 PASS` and `Ritual C FAIL` conclusions are invalidated. The independent taskbook-faithful recompute gives B3 pass `False`, C-1 pass `True`, C-2 pass `True`, and Stage D eligible `False`.
