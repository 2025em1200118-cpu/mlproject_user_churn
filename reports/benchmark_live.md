# Benchmark (live HTTP server (http://127.0.0.1:8000))

Machine: {'python': '3.13.18', 'platform': 'Linux-6.18.44-fc-v1252-x86_64-with-glibc2.39', 'cpu_count': 2}

## /predict (single record)

| n | p50 ms | p95 ms | p99 ms | mean ms | max ms | errors | req/s (sequential) |
|---|---|---|---|---|---|---|---|
| 1000 | 14.668 | 18.162 | 23.112 | 15.249 | 103.683 | 0 | 65.6 |

## /predict/batch

| records / request | p50 ms | p95 ms | p99 ms | records/s |
|---|---|---|---|---|
| 10 | 16.776 | 22.292 | 24.603 | 596.1 |
| 100 | 17.65 | 20.861 | 21.868 | 5665.7 |
| 1000 | 45.134 | 51.433 | 94.879 | 22156.2 |

## Offline batch CLI (predict_batch.py)

| rows | total s | scoring s | rows/s end-to-end | rows/s scoring only |
|---|---|---|---|---|
| 1000 | 0.674 | 0.042 | 1483.3 | 24013.0 |
| 10000 | 0.145 | 0.102 | 68852.0 | 98318.4 |
| 100000 | 1.229 | 0.913 | 81362.1 | 109557.3 |
