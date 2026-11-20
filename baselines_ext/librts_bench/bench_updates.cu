// Characterize LibRTS's update model (2D boxes) through its public
// SpatialIndex API: bulk insert, range-intersects query, single-box
// delete/update (refit) and insert (new GAS + IAS rebuild), Optimize(), and a
// brute-force check of every query's result count against the live boxes.
//
// Build: build.sh next to this file.
// Usage: bench_updates <N boxes> <Q query boxes> <U single inserts> <D single deletes/updates> [seed]

#include "rtspatial/spatial_index.cuh"
#include "rtspatial/utils/stream.h"

#include <optix_function_table_definition.h>

#include <algorithm>
#include <cstdio>
#include <random>
#include <set>
#include <vector>

using namespace rtspatial;
using coord_t = float;
using point_t = Point<coord_t, 2>;
using box_t = Envelope<point_t>;

static std::vector<box_t> randomBoxes(size_t n, std::mt19937& rng) {
  // Same shape as LibRTS's own generator (gen_data.sh): uniform positions in
  // the unit square, side lengths up to 0.005.
  std::uniform_real_distribution<float> pos(0.f, 1.f), side(0.f, 0.005f);
  std::vector<box_t> v(n);
  for (auto& b : v) {
    float x = pos(rng), y = pos(rng);
    b = box_t(point_t(x, y), point_t(x + side(rng), y + side(rng)));
  }
  return v;
}

static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v.empty() ? 0 : v[v.size() / 2];
}

static double pct(std::vector<double> v, double p) {
  std::sort(v.begin(), v.end());
  return v.empty() ? 0 : v[std::min(v.size() - 1, (size_t)(p * v.size()))];
}

// Number of (live box, query) pairs that intersect, by brute force on the GPU.
__global__ void countPairs(const box_t* boxes, const char* live, size_t n,
                           const box_t* queries, size_t q,
                           unsigned long long* out) {
  unsigned long long local = 0;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * blockDim.x) {
    if (!live[i]) continue;
    for (size_t j = 0; j < q; j++)
      if (boxes[i].Intersects(queries[j])) local++;
  }
  atomicAdd(out, local);
}

int main(int argc, char* argv[]) {
  if (argc < 5) {
    printf("usage: %s N Q U D [seed]\n", argv[0]);
    return 1;
  }
  size_t N = atol(argv[1]), Q = atol(argv[2]), U = atol(argv[3]),
         D = atol(argv[4]);
  unsigned seed = argc > 5 ? atoi(argv[5]) : 42;
  std::mt19937 rng(seed);

  auto h_boxes = randomBoxes(N, rng);
  auto h_queries = randomBoxes(Q, rng);
  auto h_extra = randomBoxes(U, rng);
  auto h_moved = randomBoxes(2 * D, rng);
  thrust::device_vector<box_t> d_boxes = h_boxes, d_queries = h_queries,
                               d_extra = h_extra;

  // Host mirror of what the index should contain, by LibRTS's implicit ids
  // (bulk boxes 0..N-1, then the single inserts in order).
  std::vector<box_t> mirror = h_boxes;
  std::vector<char> live(N, 1);
  std::set<size_t> moved;

  SpatialIndex<coord_t, 2> index;
  Config config;
  config.ptx_root = PTX_ROOT;
  config.max_geometries = N + U;
  config.max_queries = Q;
  Stream stream;
  Stopwatch sw;
  index.Init(config);

  Queue<thrust::pair<uint32_t, uint32_t>> results;
  SharedValue<Queue<thrust::pair<uint32_t, uint32_t>>::device_t> d_results;
  // Expected pairs ~ 2.5e-5 * N * Q for these box sizes; leave 4x headroom.
  size_t cap = std::max<size_t>(1 << 20, (size_t)(1e-4 * (double)(N + U) * Q));
  results.Init(cap);
  d_results.set(stream.cuda_stream(), results.DeviceObject());

  auto expected = [&]() {
    thrust::device_vector<box_t> b = mirror;
    thrust::device_vector<char> l = live;
    thrust::device_vector<unsigned long long> c(1, 0);
    countPairs<<<1024, 256>>>(thrust::raw_pointer_cast(b.data()),
                              thrust::raw_pointer_cast(l.data()), b.size(),
                              thrust::raw_pointer_cast(d_queries.data()), Q,
                              thrust::raw_pointer_cast(c.data()));
    return (size_t)c[0];
  };

  auto query = [&](const char* label) {
    std::vector<double> t;
    size_t n = 0;
    for (int r = 0; r < 6; r++) {
      results.Clear(stream.cuda_stream());
      stream.Sync();
      sw.start();
      index.Query(Predicate::kIntersects, ArrayView<box_t>(d_queries),
                  d_results.data(), stream.cuda_stream());
      n = results.size(stream.cuda_stream());
      sw.stop();
      if (r > 0) t.push_back(sw.ms());  // first run is warm-up
    }
    size_t e = expected();
    printf("%-36s query %8.3f ms  results %zu  expected %zu  %s\n", label,
           median(t), n, e, n == e ? "OK" : "MISMATCH");
    if (n != e && getenv("BENCH_DIFF")) {
      // List missing and extra pairs (box id, query id), tagging moved boxes.
      thrust::host_vector<thrust::pair<uint32_t, uint32_t>> got(n);
      thrust::copy(thrust::device_pointer_cast(results.data()), thrust::device_pointer_cast(results.data()) + n, got.begin());
      std::set<std::pair<uint32_t, uint32_t>> g;
      for (auto& x : got) g.insert({x.first, x.second});
      int shown = 0, missing = 0, extra = 0;
      for (size_t i = 0; i < mirror.size(); i++) {
        if (!live[i]) continue;
        for (size_t j = 0; j < Q; j++)
          if (mirror[i].Intersects(h_queries[j]) && !g.count({(uint32_t)i, (uint32_t)j})) {
            missing++;
            if (shown++ < 8)
              printf("    missing box %zu (%s) query %zu\n", i,
                     moved.count(i) ? "moved" : (i >= N ? "inserted" : "untouched"), j);
          }
      }
      for (auto& x : g)
        if (!live[x.first] || !mirror[x.first].Intersects(h_queries[x.second])) extra++;
      printf("    missing %d, extra %d, duplicates %zu\n", missing, extra, n - g.size());
    }
  };

  std::uniform_int_distribution<size_t> pickBulk(0, N - 1);

  // Single deletes, one call each: the box is made degenerate and the GAS
  // that LibRTS computes as touched is refit, plus the IAS.
  auto deletes = [&](const char* label) {
    std::vector<double> t;
    for (size_t i = 0; i < D; i++) {
      size_t id;
      do id = pickBulk(rng); while (!live[id]);
      thrust::device_vector<size_t> d_id(1, id);
      stream.Sync();
      sw.start();
      index.Delete(ArrayView<size_t>(d_id), stream.cuda_stream());
      stream.Sync();
      sw.stop();
      t.push_back(sw.ms());
      live[id] = 0;
    }
    printf("%-36s median %.3f  p95 %.3f ms\n", label, median(t), pct(t, 0.95));
  };

  // Single updates (move one box), one call each: refit as for deletes.
  size_t movedNext = 0;
  auto updates = [&](const char* label) {
    std::vector<double> t;
    for (size_t i = 0; i < D; i++) {
      size_t id;
      do id = pickBulk(rng); while (!live[id]);
      const box_t& nb = h_moved[movedNext++ % h_moved.size()];
      thrust::device_vector<thrust::pair<size_t, box_t>> d_u(1, thrust::make_pair(id, nb));
      stream.Sync();
      sw.start();
      index.Update(ArrayView<thrust::pair<size_t, box_t>>(d_u), stream.cuda_stream());
      stream.Sync();
      sw.stop();
      t.push_back(sw.ms());
      mirror[id] = nb;
      moved.insert(id);
    }
    printf("%-36s median %.3f  p95 %.3f ms\n", label, median(t), pct(t, 0.95));
  };

  printf("N=%zu Q=%zu U=%zu D=%zu\n", N, Q, U, D);

  // A. Bulk insert: one Insert() call builds one GAS plus the IAS.
  sw.start();
  index.Insert(ArrayView<box_t>(d_boxes), stream.cuda_stream());
  stream.Sync();
  sw.stop();
  printf("%-36s build %8.3f ms\n", "bulk insert (1 GAS)", sw.ms());
  query("after bulk insert");

  // B, C. Deletes and updates while the index is one GAS.
  if (D) {
    deletes("delete, 1 GAS");
    query("after deletes, 1 GAS");
    updates("update, 1 GAS");
    query("after updates, 1 GAS");
  }

  // D. Single-box inserts, one call each: each builds a new GAS and rebuilds
  // the IAS over all GASes.
  if (U) {
    std::vector<double> t;
    for (size_t i = 0; i < U; i++) {
      sw.start();
      index.Insert(ArrayView<box_t>(thrust::raw_pointer_cast(d_extra.data()) + i, 1),
                   stream.cuda_stream());
      stream.Sync();
      sw.stop();
      t.push_back(sw.ms());
      mirror.push_back(h_extra[i]);
      live.push_back(1);
    }
    size_t k = std::min<size_t>(100, U);
    std::vector<double> head(t.begin(), t.begin() + k), tail(t.end() - k, t.end());
    printf("%-36s first %.3f  median %.3f  p95 %.3f ms; first100 %.3f, last100 %.3f\n",
           "single insert (new GAS)", t.front(), median(t), pct(t, 0.95),
           median(head), median(tail));
    query("after single inserts");

    // E. Deletes and updates once the index has U+1 GASes.
    if (D) {
      deletes("delete, many GASes");
      query("after deletes, many GASes");
      updates("update, many GASes");
      query("after updates, many GASes");
    }

    // F. Optimize(): merge small adjacent GASes.
    sw.start();
    index.Optimize(stream.cuda_stream());
    stream.Sync();
    sw.stop();
    printf("%-36s %8.3f ms\n", "Optimize()", sw.ms());
    query("after Optimize()");
  }

  // Control: a fresh index built over the live boxes of the mirror. Its count
  // must equal the brute-force count; if the updated index differs, the
  // difference comes from the update path.
  {
    std::vector<box_t> lb;
    for (size_t i = 0; i < mirror.size(); i++) if (live[i]) lb.push_back(mirror[i]);
    thrust::device_vector<box_t> d_lb = lb;
    SpatialIndex<coord_t, 2> fresh;
    fresh.Init(config);
    fresh.Insert(ArrayView<box_t>(d_lb), stream.cuda_stream());
    results.Clear(stream.cuda_stream());
    fresh.Query(Predicate::kIntersects, ArrayView<box_t>(d_queries), d_results.data(), stream.cuda_stream());
    size_t n = results.size(stream.cuda_stream());
    printf("%-36s results %zu  expected %zu  %s\n", "control: fresh index over live boxes", n, expected(), n == expected() ? "OK" : "MISMATCH");
  }

  // G. Batched delete of 1000 boxes in one call.
  {
    std::vector<size_t> ids;
    while (ids.size() < 1000) {
      size_t id = pickBulk(rng);
      if (live[id]) { ids.push_back(id); live[id] = 0; }
    }
    thrust::device_vector<size_t> d_ids = ids;
    stream.Sync();
    sw.start();
    index.Delete(ArrayView<size_t>(d_ids), stream.cuda_stream());
    stream.Sync();
    sw.stop();
    printf("%-36s %8.3f ms\n", "delete 1000 in one call", sw.ms());
    query("after batched delete");
  }
  return 0;
}
