| workload | engine | runs | ttft p50 ms (each run) | itl mean ms (each run) | failed + wrong | instructor band |
|---|---|---|---|---|---|---|
| chat | mock-a | 1 | 92.248 | 7.107 | 0 | no matrix given |
| chat | mock-b | 1 | 92.289 | 7.234 | 0 | no matrix given |
| repeated-prefix | mock-a | 1 | 111.732 | 7.354 | 0 | no matrix given |
| repeated-prefix | mock-b | 1 | 95.714 | 7.314 | 0 | no matrix given |

| workload | what the evidence says | engine you choose | evidence level (1, 2 or 3) | what would settle it |
|---|---|---|---|---|
| chat | one run each: no spread, so no claim. Time to first token p50 (ms): mock-a 92.248, mock-b 92.289. Repeat the pass, three runs each in alternating order, to see how far one engine's own runs move. | ____ | ____ | ____ |
| repeated-prefix | one run each: no spread, so no claim. Time to first token p50 (ms): mock-a 111.732, mock-b 95.714. Repeat the pass, three runs each in alternating order, to see how far one engine's own runs move. | ____ | ____ | ____ |
