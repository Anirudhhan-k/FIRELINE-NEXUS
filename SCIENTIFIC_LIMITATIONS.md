# THE FIRELINE — Scientific Limitations

1. **Synthetic Planning Parameters:** Resource speeds, dispatch delays (`2–4 min`), and setup delays (`1–4 min`) are synthetic planning assumptions; ground travel uses `1.35 × Euclidean` road tortuosity rather than an OSM/DEM road graph.
2. **Real-World Benchmark Weather Gap:** Benchmarking non-Nilgiris FIRMS clusters (e.g. Queensland, Australia) against Mission 01's Nilgiris weather/fuel yields high worst-case error (`1,131.0 ha`); site-specific historical hourly weather/fuel is required for accurate historical reconstruction.
3. **Domain Capacity:** Single `64×64×100m` grid (`4,096 ha`) cannot represent landscape fires exceeding `4,096 ha` (e.g. 2019 Bandipur `4,419.54 ha`) without multi-tile tiling.
4. **In-Memory Operational State:** Modules 30–40 operational records are process-local in-memory; persistent DB migration is needed for multi-worker production.
5. **External Providers:** Live Sentinel-2/Landsat and SMS/Email/Radio gateways require external credentials/integrations and are explicitly marked unavailable when unconfigured.
