namespace RaCoNN.KDTrees.Tests;

[TestClass]
public sealed class DistanceTests
{
    [TestMethod]
    public void SquaredDistanceUsesTheSameUnitsForPruningRankingAndRadius()
    {
        // The split is at 0.5. Its squared distance of 0.25 must admit both halves.
        // Searching the right half first finds row 1, but row 0 wins the tie.
        var points = Enumerable.Range(0, 64).Select(i => new[] { i % 2 == 0 ? -0.5f : 0.5f }).ToArray();
        var tree = new KDTree<float>(points, SquaredDistance, SquaredLowerBound);
        int[] ids = new int[3];
        float[] distances = new float[3];

        Assert.AreEqual(3, tree.NearestNeighbors([0], ids, distances, excludedIndex: 1, radius: 0.25));
        CollectionAssert.AreEqual(new[] { 0, 2, 3 }, ids);
        CollectionAssert.AreEqual(new[] { 0.25f, 0.25f, 0.25f }, distances);
        Assert.AreEqual(0, tree.NearestNeighbors([0], ids, radius: Math.BitDecrement(0.25)));
    }

    [TestMethod]
    public void CustomDistanceWithoutBoundSearchesAllEligibleRows()
    {
        // On a circle, the nearest point may be across the entire coordinate range.
        int calls = 0;
        double CircularDistance(ReadOnlySpan<double> query, ReadOnlySpan<double> point)
        {
            calls++;
            double delta = Math.Abs(query[0] - point[0]);
            return Math.Min(delta, 360 - delta);
        }

        double[] degrees = Enumerable.Range(0, 360).Select(i => (double)i).ToArray();
        var tree = new KDTree<double>(degrees, dimensions: 1, distance: CircularDistance);
        int[] ids = new int[3];
        Assert.AreEqual(2, tree.NearestNeighbors([0], ids, excludedIndex: 0, radius: 1));
        CollectionAssert.AreEqual(new[] { 1, 359 }, ids[..2]);
        Assert.AreEqual(359, calls);
    }

    [TestMethod]
    public void CustomBoundPrunesDistantSubtrees()
    {
        int calls = 0;
        float Measure(ReadOnlySpan<float> query, ReadOnlySpan<float> point)
        {
            calls++;
            return SquaredDistance(query, point);
        }

        float[] coordinates = Enumerable.Range(0, 512).Select(i => (float)i).ToArray();
        var tree = new KDTree<float>(coordinates, [512, 1], Measure, SquaredLowerBound);
        int[] ids = new int[1];
        Assert.AreEqual(1, tree.NearestNeighbors([0], ids));
        Assert.AreEqual(0, ids[0]);
        Assert.IsTrue(calls > 0 && calls < tree.Count);
    }

    [TestMethod]
    public void LowerBoundReceivesTheSplitAxisAndCoordinatesInQueryOrder()
    {
        var points = Enumerable.Range(0, 128).Select(i => new[] { 0, i % 2 == 0 ? 14 : 16 }).ToArray();
        int bounds = 0;
        var tree = new KDTree<int>(points,
            distance: static (a, b) => Math.Abs(a[0] - b[0]) + 3 * Math.Abs(a[1] - b[1]),
            axisLowerBound: (axis, query, split) =>
            {
                bounds++;
                Assert.AreEqual(1, axis);
                Assert.AreEqual(15, query);
                Assert.AreEqual(16, split);
                return 3 * Math.Abs(query - split);
            });
        int[] ids = new int[2];
        int[] distances = new int[2];
        Assert.AreEqual(2, tree.NearestNeighbors([0, 15], ids, distances, radius: 3));
        Assert.IsTrue(bounds > 0);
        CollectionAssert.AreEqual(new[] { 0, 1 }, ids);
        CollectionAssert.AreEqual(new[] { 3, 3 }, distances);
    }

    [TestMethod]
    public void SquaredSearchMatchesExhaustiveRankingWithAndWithoutPruning()
    {
        var random = new Random(217);
        var points = Enumerable.Range(0, 513).Select(_ => new[]
        {
            random.Next(-16, 17) / 4f, random.Next(-16, 17) / 4f, random.Next(-16, 17) / 4f
        }).ToArray();
        var scan = new KDTree<float>(points, SquaredDistance);
        var tree = new KDTree<float>(points, SquaredDistance, SquaredLowerBound);
        foreach (int k in new[] { 1, 7, 129 })
        {
            int[] ids = new int[k];
            float[] distances = new float[k];
            for (int i = 0; i < 20; i++)
            {
                double radius = i % 2 == 0 ? 2.25 : double.PositiveInfinity;
                var expected = Enumerable.Range(0, points.Length).Where(j => j != i)
                    .Select(j => (Index: j, Distance: SquaredDistance(points[i], points[j])))
                    .Where(p => p.Distance <= radius)
                    .OrderBy(p => p.Distance).ThenBy(p => p.Index).Take(k).ToArray();
                foreach (var index in new[] { scan, tree })
                {
                    int found = index.NearestNeighbors(points[i], ids, distances, i, radius);
                    Assert.AreEqual(expected.Length, found);
                    for (int j = 0; j < found; j++)
                    {
                        Assert.AreEqual(expected[j].Index, ids[j]);
                        Assert.AreEqual(expected[j].Distance, distances[j]);
                    }
                }
            }
        }
    }

    [TestMethod]
    public void InvalidDistancesAndBoundsFailBeforeWriting()
    {
        var points = Enumerable.Range(0, 257).Select(i => (double)i).ToArray();
        int[] ids = Enumerable.Repeat(-1, 129).ToArray();
        Assert.ThrowsException<ArgumentException>(() => new KDTree<double>(points, 1, null, (_, a, b) => 0));
        foreach (double invalid in new[] { -1.0, double.NaN })
        {
            var badDistance = new KDTree<double>(points, 1, (_, _) => invalid);
            var badBound = new KDTree<double>(points, 1, (a, b) => Math.Abs(a[0] - b[0]), (_, _, _) => invalid);
            Assert.ThrowsException<InvalidOperationException>(() => badDistance.NearestNeighbors([0], ids));
            Assert.ThrowsException<InvalidOperationException>(() => badBound.NearestNeighbors([0], ids));
            Assert.IsTrue(ids.All(id => id == -1));
        }
    }

    [TestMethod]
    public void IntegerCoordinatesPreserveFractionalEuclideanDistances()
    {
        var tree = new KDTree<int>([[1, 1], [1, 0], [int.MinValue, 0]]);
        int[] ids = new int[3];
        double[] distances = new double[3];
        Assert.AreEqual(2, tree.NearestNeighbors([0, 0], ids, distances, radius: 1.5));
        CollectionAssert.AreEqual(new[] { 1, 0 }, ids[..2]);
        CollectionAssert.AreEqual(new[] { 1.0, Math.Sqrt(2) }, distances[..2]);
        Assert.AreEqual(1, tree.NearestNeighbors([0, 0], ids, radius: 1));
        Assert.AreEqual(3, tree.NearestNeighbors([int.MaxValue, 0], ids, distances));
        Assert.AreEqual(4294967295.0, distances[2]);
    }

    [TestMethod]
    public void LargeCoordinatesRemainDistinctForPartitioningAndDistance()
    {
        ulong[] points = Enumerable.Range(0, 65).Select(i => ulong.MaxValue - (ulong)i).ToArray();
        var tree = new KDTree<ulong>(points, 1);
        int[] ids = new int[3];
        double[] distances = new double[3];
        Assert.AreEqual(3, tree.NearestNeighbors([points[32]], ids, distances));
        CollectionAssert.AreEqual(new[] { 32, 31, 33 }, ids);
        CollectionAssert.AreEqual(new[] { 0.0, 1.0, 1.0 }, distances);

        var decimals = new KDTree<decimal>([decimal.MaxValue, decimal.MaxValue - 1, decimal.MinValue], 1);
        Assert.AreEqual(2, decimals.NearestNeighbors([decimal.MaxValue - 1], ids, distances, radius: 1));
        CollectionAssert.AreEqual(new[] { 1, 0 }, ids[..2]);
        CollectionAssert.AreEqual(new[] { 0.0, 1.0 }, distances[..2]);
    }

    private static float SquaredDistance(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        float sum = 0;
        for (int i = 0; i < a.Length; i++)
        {
            float delta = a[i] - b[i];
            sum += delta * delta;
        }
        return sum;
    }

    private static float SquaredLowerBound(int axis, float query, float split) => (query - split) * (query - split);
}
