using System.Runtime.InteropServices;

[assembly: Parallelize(Scope = ExecutionScope.MethodLevel)]

namespace RaCoNN.KDTrees.Tests;

[TestClass]
public sealed class KDTreeTests
{
    [DataTestMethod]
    [DataRow(1, 17)]
    [DataRow(2, 33)]
    [DataRow(3, 513)]
    [DataRow(7, 265)]
    public void SearchesMatchExhaustiveRanking(int dimensions, int count)
    {
        var random = new Random(31337);
        // A small grid creates repeated coordinates, including points exactly on split planes.
        var points = Enumerable.Range(0, count)
            .Select(_ => Enumerable.Range(0, dimensions).Select(_ => (double)random.Next(-5, 6)).ToArray())
            .ToArray();

        var tree = new KDTree<double>(points);
        foreach (int k in new[] { 0, 1, 7, 16, 129, count + 1 })
        {
            for (int i = 0; i < 12; i++)
            {
                CheckSearch(tree, points, points[i], k, excludedIndex: i);
                CheckSearch(tree, points, points[i], k, radius: 3);
                var query = Enumerable.Range(0, dimensions).Select(_ => random.NextDouble() * 20 - 10).ToArray();
                CheckSearch(tree, points, query, k);
            }
        }
    }

    [TestMethod]
    public void CoincidentRowsRetainTheirOwnIndicesAndExcludeOnlyTheRequestedRow()
    {
        var tree = new KDTree<double>(new double[2048], dimensions: 2);
        int[] ids = new int[5];
        Assert.AreEqual(5, tree.NearestNeighbors([0, 0], ids, excludedIndex: 2, radius: 0));
        CollectionAssert.AreEqual(new[] { 0, 1, 3, 4, 5 }, ids);
    }

    [TestMethod]
    public void CoincidentSubtreeCompetesWithOrdinaryLeaves()
    {
        // The left half contains only zeros. The right half starts at one.
        var points = Enumerable.Range(0, 64).Select(i => new[] { i % 2 == 0 ? 0.0 : (i + 1) / 2 }).ToArray();
        var tree = new KDTree<double>(points);
        CheckSearch(tree, points, [0], 40, excludedIndex: 2, radius: 0);
        CheckSearch(tree, points, [0.5], 5, excludedIndex: 0, radius: 0.5);
        CheckSearch(tree, points, [1], 5, excludedIndex: 1, radius: 1);
    }

    [TestMethod]
    public void TiedNeighborsInOppositeHalvesAreOrderedByOriginalIndex()
    {
        var points = Enumerable.Range(0, 200).Select(i => new[] { i % 2 == 0 ? -1.0 : 1.0 }).ToArray();
        var tree = new KDTree<double>(points);
        CheckSearch(tree, points, [0], 10, excludedIndex: 1, radius: 1);
        CheckSearch(tree, points, [1], 120, excludedIndex: 3, radius: 0);
    }

    [TestMethod]
    public void RepresentableDistancesSurviveOverflowAndUnderflowOfTheirSquares()
    {
        var tree = new KDTree<double>([[2e200, 0], [1e200, 0], [2e-200, 0], [1e-200, 0]]);
        int[] ids = new int[4];
        double[] distances = new double[4];

        Assert.AreEqual(4, tree.NearestNeighbors([0, 0], ids, distances));
        CollectionAssert.AreEqual(new[] { 3, 2, 1, 0 }, ids);
        CollectionAssert.AreEqual(new[] { 1e-200, 2e-200, 1e200, 2e200 }, distances);
        Assert.AreEqual(0, tree.NearestNeighbors([0, 0], ids, radius: 0));
        Assert.AreEqual(3, tree.NearestNeighbors([0, 0], ids, radius: 1e200));
    }

    [TestMethod]
    public void PermutedIntegerCoordinatesTieAtTheInclusiveRadius()
    {
        // 536895249^2 + 46342^2 + 6^2 = 536895251^2.
        const double radius = 536895251;
        var tree = new KDTree<double>([[536895249, 46342, 6], [46342, 536895249, 6], [6, 46342, 536895249]]);
        int[] ids = new int[3];
        double[] distances = new double[3];

        Assert.AreEqual(3, tree.NearestNeighbors([0, 0, 0], ids, distances, radius: radius));
        CollectionAssert.AreEqual(new[] { 0, 1, 2 }, ids);
        CollectionAssert.AreEqual(new[] { radius, radius, radius }, distances);
        Assert.AreEqual(0, tree.NearestNeighbors([0, 0, 0], ids, radius: Math.BitDecrement(radius)));
    }

    [TestMethod]
    public void SubnormalDistancesAreRoundedAfterAllDimensionsContribute()
    {
        const double e = double.Epsilon;
        var tree = new KDTree<double>([[e, e, e, e], [e, 0, 0, 0], [0, 0, 0, 0]]);
        int[] ids = new int[3];
        double[] distances = new double[3];

        Assert.AreEqual(3, tree.NearestNeighbors([0, 0, 0, 0], ids, distances));
        CollectionAssert.AreEqual(new[] { 2, 1, 0 }, ids);
        CollectionAssert.AreEqual(new[] { 0, e, 2 * e }, distances);
        Assert.AreEqual(2, tree.NearestNeighbors([0, 0, 0, 0], ids, radius: e));
    }

    [TestMethod]
    public void OverflowingDifferencesHaveInfiniteDistance()
    {
        const double max = double.MaxValue;
        var tree = new KDTree<double>([[-max, 0], [0, 0]]);
        int[] ids = new int[2];
        double[] distances = new double[2];

        Assert.AreEqual(2, tree.NearestNeighbors([max, 0], ids, distances));
        CollectionAssert.AreEqual(new[] { 1, 0 }, ids);
        CollectionAssert.AreEqual(new[] { max, double.PositiveInfinity }, distances);
        Assert.AreEqual(1, tree.NearestNeighbors([max, 0], ids, radius: max));
    }

    [TestMethod]
    public void RankingAndRadiusUseDistancesBeforeRoundingToFloat()
    {
        var tree = new KDTree<float>([[1, 0.0001f], [1, 0]]);
        int[] ids = new int[2];
        float[] distances = new float[2];

        Assert.AreEqual(2, tree.NearestNeighbors([0, 0], ids, distances));
        CollectionAssert.AreEqual(new[] { 1, 0 }, ids);
        CollectionAssert.AreEqual(new[] { 1f, 1f }, distances);
        Assert.AreEqual(1, tree.NearestNeighbors([0, 0], ids, radius: 1));
        Assert.AreEqual(1, ids[0]);
    }

    [TestMethod]
    public void RadiusIncludesBoundaryAndLeavesUnusedSlotsUntouched()
    {
        var tree = new KDTree<float>([3, 4, 0, 0, -3, 4, 6, 0], [4, 2]);
        int[] ids = [-1, -1, -1, -1];
        float[] distances = [-1, -1, -1, -1, -1];

        Assert.AreEqual(3, tree.NearestNeighbors([0, 0], ids, distances, radius: 5));
        CollectionAssert.AreEqual(new[] { 1, 0, 2, -1 }, ids);
        CollectionAssert.AreEqual(new[] { 0f, 5f, 5f, -1f, -1f }, distances);
        Assert.AreEqual(0, tree.NearestNeighbors([1, 1], ids, distances, radius: 0));
        CollectionAssert.AreEqual(new[] { 1, 0, 2, -1 }, ids);
    }

    [TestMethod]
    public void TensorAndJaggedInputsAreCopiedBeforePartitioning()
    {
        float[] data = Enumerable.Range(0, 120).Select(i => (float)i).ToArray();
        var rows = data.Chunk(3).ToArray();
        var tensorTree = new KDTree<float>(data.AsSpan(), [40, 3]);
        var rowTree = new KDTree<float>(rows);
        CollectionAssert.AreEqual(Enumerable.Range(0, 120).Select(i => (float)i).ToArray(), data);
        CollectionAssert.AreEqual(data, rows.SelectMany(row => row).ToArray());
        Array.Fill(data, -1);
        foreach (var row in rows) Array.Fill(row, -1);

        Span<float> query = stackalloc float[] { 60, 61, 62 };
        Span<int> indices = stackalloc int[3];
        foreach (var tree in new[] { tensorTree, rowTree })
        {
            Assert.AreEqual(40, tree.Count);
            Assert.AreEqual(3, tree.Dimensions);
            Assert.AreEqual(3, tree.NearestNeighbors(query, indices));
            CollectionAssert.AreEqual(new[] { 20, 19, 21 }, indices.ToArray());
        }
    }

    [TestMethod]
    public void EmptyAndExcludedSingletonHaveNoNeighbors()
    {
        var empty = new KDTree<double>([], [0, 3]);
        var singleton = new KDTree<double>([[1, 2, 3]]);
        int[] ids = [-1];
        Assert.AreEqual(0, empty.NearestNeighbors([0, 0, 0], ids));
        Assert.AreEqual(0, singleton.NearestNeighbors([1, 2, 3], ids, excludedIndex: 0));
        Assert.AreEqual(-1, ids[0]);
    }

    [TestMethod]
    public void RejectsMalformedInputBeforeBuilding()
    {
        Assert.ThrowsException<ArgumentOutOfRangeException>(() => new KDTree<float>([], 0));
        Assert.ThrowsException<ArgumentException>(() => new KDTree<float>([1, 2, 3], 2));
        Assert.ThrowsException<ArgumentException>(() => new KDTree<float>([1, 2], [2]));
        Assert.ThrowsException<ArgumentException>(() => new KDTree<float>([1, 2], [2, 2]));
        Assert.ThrowsException<ArgumentException>(() => new KDTree<float>([], [long.MaxValue, 2]));
        Assert.ThrowsException<ArgumentException>(() => new KDTree<float>([], [0, 0]));
        Assert.ThrowsException<ArgumentException>(() => new KDTree<float>([]));
        Assert.ThrowsException<ArgumentException>(() => new KDTree<float>([[0], null!]));
        Assert.ThrowsException<ArgumentException>(() => new KDTree<float>([[0], [1, 2]]));

        var rows = Assert.ThrowsException<ArgumentException>(() => new KDTree<float>([[float.NaN]]));
        Assert.AreEqual("points", rows.ParamName);
        var flat = Assert.ThrowsException<ArgumentException>(() => new KDTree<float>([float.NegativeInfinity], 1));
        Assert.AreEqual("coordinates", flat.ParamName);
    }

    [TestMethod]
    public void RejectsInvalidQueriesBeforeWriting()
    {
        var tree = new KDTree<float>([1, 2, 3], 1);
        int[] ids = [-1, -1];
        Assert.ThrowsException<ArgumentException>(() => tree.NearestNeighbors([1, 2], ids));
        var invalid = Assert.ThrowsException<ArgumentException>(() => tree.NearestNeighbors([float.NaN], ids));

        Assert.AreEqual("query", invalid.ParamName);
        Assert.ThrowsException<ArgumentOutOfRangeException>(() => tree.NearestNeighbors([1], ids, excludedIndex: 3));
        Assert.ThrowsException<ArgumentOutOfRangeException>(() => tree.NearestNeighbors([1], ids, excludedIndex: -2));
        Assert.ThrowsException<ArgumentOutOfRangeException>(() => tree.NearestNeighbors([1], ids, radius: -1));
        Assert.ThrowsException<ArgumentOutOfRangeException>(() => tree.NearestNeighbors([1], ids, radius: double.NaN));
        Assert.ThrowsException<ArgumentException>(() => tree.NearestNeighbors([1], ids, new float[1]));
        Assert.ThrowsException<ArgumentException>(() => tree.NearestNeighbors([1], ids, MemoryMarshal.Cast<int, float>(ids.AsSpan())));
        CollectionAssert.AreEqual(new[] { -1, -1 }, ids);
    }

    [TestMethod]
    public void ConcurrentQueriesShareOnlyTheTree()
    {
        var points = Enumerable.Range(0, 512).Select(i => new[] { 1.0, i * 0.125 }).ToArray();
        var tree = new KDTree<double>(points);
        Parallel.For(0, 128, i => CheckSearch(tree, points, points[i], i % 2 == 0 ? 1 : 160, excludedIndex: i));
    }

    private static void CheckSearch(KDTree<double> tree, double[][] points, double[] query, int k,
        int excludedIndex = -1, double radius = double.PositiveInfinity)
    {
        var expected = points.Select((point, index) => (Index: index, Distance: Distance(point, query)))
            .Where(item => item.Index != excludedIndex && item.Distance <= radius)
            .OrderBy(item => item.Distance).ThenBy(item => item.Index).Take(k).ToArray();
        var ids = Enumerable.Repeat(-1, k).ToArray();
        var distances = Enumerable.Repeat(-1.0, k).ToArray();
        int found = tree.NearestNeighbors(query, ids, distances, excludedIndex, radius);

        Assert.AreEqual(expected.Length, found);
        for (int i = 0; i < found; i++)
        {
            Assert.AreEqual(expected[i].Index, ids[i]);
            Assert.AreEqual(expected[i].Distance, distances[i], 1e-12);
        }
        for (int i = found; i < k; i++)
        {
            Assert.AreEqual(-1, ids[i]);
            Assert.AreEqual(-1.0, distances[i]);
        }
    }

    private static double Distance(double[] point, double[] query)
    {
        double sum = 0;
        for (int i = 0; i < point.Length; i++)
            sum += (point[i] - query[i]) * (point[i] - query[i]);
        return Math.Sqrt(sum);
    }
}
