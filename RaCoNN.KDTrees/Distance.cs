using System.Numerics;

namespace RaCoNN.KDTrees;

/// <summary>
/// Couples point distances with the lower bound used to discard a subtree.
/// Only the built-in Euclidean distance can assume the usual split-plane bound.
/// </summary>
internal readonly struct Distance<T> where T : INumber<T>
{
    private readonly Func<ReadOnlySpan<T>, ReadOnlySpan<T>, T>? compute;
    private readonly Func<int, T, T, T>? axisLowerBound;

    internal bool CanPrune => compute == null || axisLowerBound != null;

    internal Distance(Func<ReadOnlySpan<T>, ReadOnlySpan<T>, T>? distance, Func<int, T, T, T>? axisLowerBound)
    {
        if (distance == null && axisLowerBound != null)
            throw new ArgumentException("A custom lower bound requires a distance function.", nameof(axisLowerBound));

        compute = distance;
        this.axisLowerBound = axisLowerBound;
    }

    internal double Between(ReadOnlySpan<T> query, ReadOnlySpan<T> point) =>
        compute == null ? EuclideanDistance.Compute(query, point) : CheckedResult(compute(query, point));

    internal double LowerBound(int axis, T query, T split)
    {
        if (compute == null) return Math.Abs(Coordinate.Difference(query, split));
        return axisLowerBound == null ? 0 : CheckedResult(axisLowerBound(axis, query, split));
    }

    private static double CheckedResult(T value)
    {
        if (T.IsNaN(value) || value < T.Zero)
            throw new InvalidOperationException("Distances and lower bounds must be nonnegative and cannot be NaN.");
        return double.CreateChecked(value);
    }
}
