using System.Numerics;

namespace RaCoNN.KDTrees.Tests;

[TestClass]
public sealed class PointRangeTests
{
    [TestMethod]
    public void WidestAxisDistinguishesWidthsThatOverflowTheCoordinateType()
    {
        CheckWidestAxis((Half)40000, (Half)60000);
        CheckWidestAxis(2e38f, 3e38f);
        CheckWidestAxis(1e308, 1.5e308);
    }

    [TestMethod]
    public void AdjacentSubnormalCoordinatesStillSplit()
    {
        double[] coordinates = [0, double.Epsilon];
        int[] indices = [0, 1];
        var points = new PointRange<double>(coordinates, indices, 1);
        var split = points.Partition();
        Assert.IsFalse(split.IsCoincident);
        Assert.AreEqual(double.Epsilon, split.Position);
    }

    private static void CheckWidestAxis<T>(T narrow, T wide) where T : unmanaged, IFloatingPointIeee754<T>
    {
        T[] coordinates = [-narrow, -wide, narrow, wide];
        int[] indices = [0, 1];
        var points = new PointRange<T>(coordinates, indices, 2);
        Assert.AreEqual(1, points.Partition().Axis, typeof(T).Name);
    }
}
