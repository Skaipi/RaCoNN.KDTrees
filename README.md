# RaCoNN.KDTrees

`KDTree<T>` is an immutable index for exact nearest-neighbor search. It uses
Euclidean distance by default and accepts a custom distance function.
Build it once to query a fixed set of points repeatedly. Each input row
represents one point. Its original zero-based index identifies it even when
other rows have identical coordinates.

RaCoNN uses these indices to build ranked neighbor lists for data with one to
three dimensions. The tree accepts any positive number of dimensions, but
searches are most effective in low dimensions. The library targets .NET 10
and has no external package dependencies.

## Find the neighbors of a row

A query can be any point in the same coordinate space. To find the neighbors
of an indexed row, pass its index as `excludedIndex`. This excludes only
that row, leaving other points at the same location eligible.

`NearestNeighbors` writes up to `indices.Length` results in order of increasing
distance and returns the number written. The smaller row index wins a tie.
An optional `radius` limits the search to points at or within that distance.

```csharp
using System;
using RaCoNN.KDTrees;

double[][] points = [[0, 0], [3, 4], [0, 0], [-3, 4], [6, 0]];
var tree = new KDTree<double>(points);

Span<int> indices = stackalloc int[4];
Span<double> distances = stackalloc double[4];
int found = tree.NearestNeighbors(points[0], indices, distances,
    excludedIndex: 0, radius: 5);

for (int i = 0; i < found; i++)
    Console.WriteLine($"Row {indices[i]} at distance {distances[i]}");
```

The first result is row 2 at distance 0. Rows 1 and 3 both lie on the radius
boundary at distance 5, so they follow in index order. Row 4 is outside the
radius. The fourth slot in each buffer remains untouched.

## Input and ownership

The tree owns a copy of the coordinates. You can reuse or release the input
storage after construction. Build a new tree to index a changed dataset.

`Count` gives the number of rows and `Dimensions` the width of each row.
All coordinates must be finite. The coordinate type `T` must be unmanaged
and implement `INumber<T>`. This includes integer types, `decimal`, `Half`,
`float` and `double`.

| Input | Layout |
| --- | --- |
| `T[][] points` | At least one row. All rows must be non-null and have the same positive length. |
| `ReadOnlySpan<T> coordinates, int dimensions` | Consecutive rows of width `dimensions`. The width must be positive and divide the buffer length evenly. |
| `ReadOnlySpan<T> coordinates, ReadOnlySpan<long> shape` | A row-major matrix with shape `[rows, dimensions]`, positive width and exactly `rows * dimensions` coordinates. |

An empty dataset needs an explicit width. For example,
`new KDTree<double>([], dimensions: 2)` accepts two-dimensional queries and
returns zero neighbors.

## Query limits and result buffers

Supply exactly `Dimensions` finite coordinates for each query. The tree
validates the query and buffers before writing any results.

- `excludedIndex` accepts an original row index. The default `-1` excludes no rows.
- `radius` uses the units of the distance function. Its default is positive
  infinity. Zero selects points at distance zero. Negative values and `NaN`
  are invalid.
- `indices` can be empty, in which case the search returns zero. To retrieve
  every match within a radius, provide space for `Count` indices.
- Omit `distances` for indices alone. A nonempty distance buffer must have
  at least as many slots as `indices` and must not overlap it.

Only `indices[..found]` and the corresponding distances belong to the
current query. You can reuse buffers across successive calls without
clearing them. Concurrent queries can share the tree if each has separate
output buffers and any custom functions are thread-safe.

## Choosing a distance function

All three input formats support a `distance` function that takes the query and an
indexed row as two `ReadOnlySpan<T>` values and returns a distance of type
`T`. Smaller values rank first. The same coordinates must always give the
same distance. The tree rejects negative results and `NaN`.

A distance function alone is sufficient for correct results. Without a
geometric bound, the index keeps the rows in input order and scans every
eligible row. To enable pruning, supply `axisLowerBound(axis, query, split)`.
It receives a zero-based axis, the query coordinate along that axis and
the coordinate of the split plane. Its result of type `T` must be
nonnegative and **no greater than the distance to any point on the
opposite side of the split**, including points on the plane. An overestimate
can silently discard a closer neighbor. Omit the bound if you cannot
guarantee it for the arithmetic your distance function uses.

### Squared Euclidean distance

Squaring a nonnegative distance preserves its order in exact arithmetic.
The search needs no square root if the point distances, split bounds and
radius all use squared units. A Euclidean radius of 5 becomes 25.

The following example requires a separate HNSWIndex build that exposes
`SquaredEuclideanMetric.Compute(ReadOnlySpan<float>, ReadOnlySpan<float>)`.
The array-only overload in HNSWIndex 1.6.0 cannot be passed directly.

```csharp
using System;
using HNSWIndex.Metrics;
using RaCoNN.KDTrees;

float[][] points = [[3, 4], [1, 0], [6, 0]];
var tree = new KDTree<float>(points,
    distance: SquaredEuclideanMetric.Compute,
    axisLowerBound: static (_, query, split) => (query - split) * (query - split));

Span<int> indices = stackalloc int[3];
Span<float> squaredDistances = stackalloc float[3];
int found = tree.NearestNeighbors([0, 0], indices, squaredDistances, radius: 25);
// Rows 1 and 0, with squared distances 1 and 25.
```

This function computes in `float`. A squared distance can overflow or round
to zero even when the ordinary Euclidean distance is representable. Keep
the default for data where that loss of precision would affect the ranking.

### Distance precision

The default computes Euclidean distances in `double`. Custom results are
converted to `double` for ranking and radius checks. Only equal values at
that precision tie by row index. Rounding can affect the order of nearly
equal distances or whether a point falls within the radius.

The output buffer determines the final conversion. For integer coordinates,
pass a `Span<double>` to `NearestNeighbors<double>` to retain fractional
distances. Integer buffers truncate fractions. Two distinct distances can
round to the same `float` or `Half`, so preserve the returned order if you
need ranks. Distances that overflow in `double` tie at positive infinity
and any finite radius excludes them.

## Using SharpBind tensors

A contiguous SharpBind matrix exposes the row-major span and shape that
the tree accepts. Construct the tree inside the tensor's `Read` callback.
The copy belongs to the tree, so the input tensor can be disposed after
the callback returns.

```csharp
using RaCoNN.KDTrees;
using SharpBind;

static KDTree<float> Build(Tensor<float> points) =>
    points.Read(static view => new KDTree<float>(view.AsSpan(), view.Shape));

static int Search(KDTree<float> tree, ReadOnlyTensorView<float> query,
    TensorView<int> indices, TensorView<float> distances) =>
    tree.NearestNeighbors(query.AsSpan(), indices.AsSpan(), distances.AsSpan());
```

Keep the storage behind the query and output views alive throughout the search.
Make strided input contiguous before calling `AsSpan()`. For a batch, slice
the query and output spans by row and keep the result count for each row.

## How pruning preserves the result

The tree partitions rows along the axis with the greatest spread. The
median coordinate defines a split plane. Points on the plane can belong
to either half. Each row moves with its original index, and each half
occupies a contiguous range so the search can scan leaves sequentially.

When all rows in a range have identical coordinates, splitting them
cannot narrow the search. The tree can sort their indices once and
compute a single distance for the whole group on each visit.

A search visits the nearer half first. The radius bounds the search until
it finds the requested number of candidates. A max-heap then keeps the
farthest candidate at its root. As closer points displace that candidate,
the search can use the new root's distance to narrow the search further.

For Euclidean distance, every point in the other half is at least as far
away as the split plane. The absolute difference between the query and
split coordinates gives that lower bound. Search can skip the other half
only when the bound
**exceeds** the limit. At equality, a point may still qualify at the radius
boundary or win a tie by having a smaller row index. Any change to the
distance function must preserve a valid lower bound for pruning.

For `n` points of width `d`, partitioning takes expected `O(d n log n)` time.
Construction without a bound takes `O(d n)` time. Both use `O(d n)` index
space. A query for up to `k` neighbors uses `O(k + log n)` temporary space.
Small candidate sets fit on the stack and
larger ones use a pooled buffer. As dimensionality increases, fewer splits
may rule out candidates and a query can visit every point.
