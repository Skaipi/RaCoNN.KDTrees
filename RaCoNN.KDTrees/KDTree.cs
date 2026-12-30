using System.Buffers;
using System.Numerics;
using System.Runtime.InteropServices;

namespace RaCoNN.KDTrees;

/// <summary>
/// An immutable nearest-neighbor index. Rows keep their original, zero-based indices.
/// Queries may run concurrently with independent output buffers and thread-safe distance functions.
/// </summary>
/// <remarks>
/// Euclidean distance is the default. A custom distance takes the query and an indexed row.
/// An optional lower bound takes the axis index, query coordinate and split coordinate.
/// It must never exceed the distance to any point across the split. Without a bound,
/// a custom distance is evaluated by an exhaustive scan. Both functions must be deterministic
/// and return nonnegative values in the same units as the radius.
/// </remarks>
public sealed class KDTree<T> where T : unmanaged, INumber<T>
{
    private const int LeafSize = 16;
    private const int MaxStackNeighbors = 128; // About 2 KiB of candidate storage per query.
    private readonly T[] coordinates;
    private readonly int[] indices;
    private readonly Split<T>[] splits;
    private readonly Distance<T> distance;

    // Both construction and search derive the same row ranges from the path to a node.
    private readonly record struct Subtree(int Node, int Start, int Count)
    {
        internal bool FitsInLeaf => Count <= LeafSize;
        internal Subtree Left => new(2 * Node, Start, Count / 2);
        internal Subtree Right => new(2 * Node + 1, Start + Count / 2, Count - Count / 2);
    }

    private Subtree Root => new(1, 0, Count);

    /// <summary>Number of indexed points.</summary>
    public int Count => indices.Length;

    /// <summary>Number of coordinates per point.</summary>
    public int Dimensions { get; }

    /// <summary>Copy a row-major matrix of finite coordinates with the specified positive row width.</summary>
    public KDTree(ReadOnlySpan<T> coordinates, int dimensions)
        : this(coordinates, dimensions, distance: null) { }

    /// <summary>Index row-major coordinates with a distance function and an optional split-plane lower bound.</summary>
    public KDTree(ReadOnlySpan<T> coordinates, int dimensions,
        Func<ReadOnlySpan<T>, ReadOnlySpan<T>, T>? distance, Func<int, T, T, T>? axisLowerBound = null)
        : this(CopyCoordinates(coordinates, dimensions), dimensions, nameof(coordinates), new(distance, axisLowerBound)) { }

    /// <summary>Copy a contiguous, rank-two tensor with shape [point count, dimensions].</summary>
    public KDTree(ReadOnlySpan<T> coordinates, ReadOnlySpan<long> shape)
        : this(coordinates, GetDimensions(coordinates.Length, shape)) { }

    /// <summary>Index a contiguous matrix with a distance function and an optional split-plane lower bound.</summary>
    public KDTree(ReadOnlySpan<T> coordinates, ReadOnlySpan<long> shape,
        Func<ReadOnlySpan<T>, ReadOnlySpan<T>, T>? distance, Func<int, T, T, T>? axisLowerBound = null)
        : this(coordinates, GetDimensions(coordinates.Length, shape), distance, axisLowerBound) { }

    /// <summary>Copy a nonempty collection of equal-width rows.</summary>
    public KDTree(T[][] points)
        : this(points, distance: null) { }

    /// <summary>Index equal-width rows with a distance function and an optional split-plane lower bound.</summary>
    public KDTree(T[][] points, Func<ReadOnlySpan<T>, ReadOnlySpan<T>, T>? distance,
        Func<int, T, T, T>? axisLowerBound = null)
        : this(Flatten(points), points[0].Length, nameof(points), new(distance, axisLowerBound)) { }

    private KDTree(T[] coordinates, int dimensions, string paramName, Distance<T> distance)
    {
        this.distance = distance;
        this.coordinates = coordinates;
        Dimensions = dimensions;
        ValidateCoordinates(coordinates, paramName);
        indices = new int[coordinates.Length / dimensions];
        for (int i = 0; i < indices.Length; i++) indices[i] = i;

        // Without a geometric lower bound, partitioning cannot eliminate any candidates.
        if (Root.FitsInLeaf || !distance.CanPrune)
        {
            splits = [];
            return;
        }

        // One-based indexing needs space through the last possible level of internal nodes.
        int leaves = (Count - 1) / LeafSize + 1;
        splits = new Split<T>[BitOperations.RoundUpToPowerOf2((uint)leaves)];
        Build(Root);
    }

    private void Build(Subtree tree)
    {
        if (tree.FitsInLeaf) return;

        var split = GetPointRange(tree).Partition();
        splits[tree.Node] = split;
        if (split.IsCoincident) return;

        Build(tree.Left);
        Build(tree.Right);
    }

    private PointRange<T> GetPointRange(Subtree tree) => new(
        coordinates.AsSpan(tree.Start * Dimensions, tree.Count * Dimensions),
        indices.AsSpan(tree.Start, tree.Count), Dimensions);

    /// <summary>Find up to <c>indices.Length</c> neighbors ordered by distance, then by original row index.</summary>
    /// <remarks>Ordering and the radius test use double precision before conversion to <typeparamref name="T"/>.</remarks>
    /// <param name="query">One finite coordinate per dimension.</param>
    /// <param name="indices">Destination for the original row indices.</param>
    /// <param name="distances">Optional, disjoint destination for distances, at least as long as indices.</param>
    /// <param name="excludedIndex">Row to skip, or -1 to consider all rows.</param>
    /// <param name="radius">Inclusive maximum in the units of the distance function.</param>
    /// <returns>Number of entries written. Unused output slots are unchanged.</returns>
    public int NearestNeighbors(ReadOnlySpan<T> query, Span<int> indices, Span<T> distances = default,
        int excludedIndex = -1, double radius = double.PositiveInfinity)
        => NearestNeighbors<T>(query, indices, distances, excludedIndex, radius);

    /// <summary>Write distances in a different numeric type, such as double for integer coordinates.</summary>
    /// <remarks>Conversion uses <c>TDistance.CreateTruncating</c> after ranking and radius filtering.</remarks>
    public int NearestNeighbors<TDistance>(ReadOnlySpan<T> query, Span<int> indices, Span<TDistance> distances,
        int excludedIndex = -1, double radius = double.PositiveInfinity) where TDistance : unmanaged, INumber<TDistance>
    {
        if (query.Length != Dimensions)
            throw new ArgumentException("Query width must match the indexed points.", nameof(query));
        ValidateCoordinates(query, nameof(query));
        if (excludedIndex < -1 || excludedIndex >= Count)
            throw new ArgumentOutOfRangeException(nameof(excludedIndex));
        if (double.IsNaN(radius) || radius < 0)
            throw new ArgumentOutOfRangeException(nameof(radius));
        if (!distances.IsEmpty && distances.Length < indices.Length)
            throw new ArgumentException("Expected space for a distance per index.", nameof(distances));
        if (!distances.IsEmpty && MemoryMarshal.AsBytes(indices).Overlaps(MemoryMarshal.AsBytes(distances)))
            throw new ArgumentException("Index and distance buffers overlap.", nameof(distances));

        int capacity = Math.Min(indices.Length, excludedIndex < 0 ? Count : Count - 1);
        if (capacity == 0) return 0;

        Neighbor[]? rented = null;
        Span<Neighbor> buffer = capacity <= MaxStackNeighbors
            ? stackalloc Neighbor[capacity]
            : (rented = ArrayPool<Neighbor>.Shared.Rent(capacity)).AsSpan(0, capacity);
        try
        {
            var nearest = new NearestPoints(buffer, radius);
            if (splits.Length == 0) Scan(Root, query, excludedIndex, ref nearest);
            else Search(Root, query, excludedIndex, ref nearest);
            return nearest.WriteResults(indices, distances);
        }
        finally
        {
            if (rented != null) ArrayPool<Neighbor>.Shared.Return(rented);
        }
    }

    private void Search(Subtree tree, ReadOnlySpan<T> query, int excludedIndex, ref NearestPoints nearest)
    {
        if (tree.FitsInLeaf)
        {
            Scan(tree, query, excludedIndex, ref nearest);
            return;
        }

        var split = splits[tree.Node];
        if (split.IsCoincident)
        {
            SearchCoincidentPoints(tree, query, excludedIndex, ref nearest);
            return;
        }

        T coordinate = query[split.Axis];
        var near = tree.Left;
        var far = tree.Right;
        if (coordinate >= split.Position) (near, far) = (far, near);

        // The near half may tighten the bound. A tie across the plane can still improve the row index.
        Search(near, query, excludedIndex, ref nearest);
        if (distance.LowerBound(split.Axis, coordinate, split.Position) <= nearest.Limit)
            Search(far, query, excludedIndex, ref nearest);
    }

    private void Scan(Subtree tree, ReadOnlySpan<T> query, int excludedIndex, ref NearestPoints nearest)
    {
        for (int i = tree.Start; i < tree.Start + tree.Count; i++)
        {
            int index = indices[i];
            if (index == excludedIndex) continue;
            nearest.TryAdd(index, distance.Between(query, Point(i)));
        }
    }

    private void SearchCoincidentPoints(Subtree tree, ReadOnlySpan<T> query, int excludedIndex, ref NearestPoints nearest)
    {
        double commonDistance = distance.Between(query, Point(tree.Start));
        foreach (int index in indices.AsSpan(tree.Start, tree.Count))
        {
            // Once an index loses a tie, all subsequent indices lose it too.
            if (index != excludedIndex && !nearest.TryAdd(index, commonDistance)) break;
        }
    }

    private ReadOnlySpan<T> Point(int position) => coordinates.AsSpan(position * Dimensions, Dimensions);

    private static void ValidateCoordinates(ReadOnlySpan<T> coordinates, string paramName)
    {
        foreach (T value in coordinates)
            if (!T.IsFinite(value)) throw new ArgumentException("Coordinates must be finite.", paramName);
    }

    private static int GetDimensions(int length, ReadOnlySpan<long> shape)
    {
        if (shape.Length != 2 || shape[1] <= 0 || shape[1] > int.MaxValue ||
            length % shape[1] != 0 || shape[0] != length / shape[1])
            throw new ArgumentException("Expected a matrix shape matching the coordinate buffer.", nameof(shape));
        return (int)shape[1];
    }

    private static T[] CopyCoordinates(ReadOnlySpan<T> coordinates, int dimensions)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(dimensions);
        if (coordinates.Length % dimensions != 0)
            throw new ArgumentException("Expected a whole number of rows.", nameof(coordinates));
        return coordinates.ToArray();
    }

    private static T[] Flatten(T[][] points)
    {
        ArgumentNullException.ThrowIfNull(points);
        if (points.Length == 0 || points[0] == null || points[0].Length == 0)
            throw new ArgumentException("Expected at least one nonempty row.", nameof(points));

        int dimensions = points[0].Length;
        var coordinates = new T[checked(points.Length * dimensions)];
        for (int i = 0; i < points.Length; i++)
        {
            if (points[i] == null || points[i].Length != dimensions)
                throw new ArgumentException("Rows must be non-null and have equal width.", nameof(points));
            points[i].AsSpan().CopyTo(coordinates.AsSpan(i * dimensions, dimensions));
        }
        return coordinates;
    }
}
