using System.Numerics;

namespace RaCoNN.KDTrees;

internal readonly record struct Split<T>(int Axis, T Position) where T : unmanaged
{
    internal static Split<T> Coincident => new(-1, default);
    internal bool IsCoincident => Axis < 0;
}

/// <summary>
/// Writable view of the rows being partitioned. Each row moves with its original index.
/// </summary>
internal readonly ref struct PointRange<T> where T : unmanaged, INumber<T>
{
    private readonly Span<T> coordinates;
    private readonly Span<int> indices;
    private readonly int dimensions;

    internal PointRange(Span<T> coordinates, Span<int> indices, int dimensions)
    {
        this.coordinates = coordinates;
        this.indices = indices;
        this.dimensions = dimensions;
    }

    /// <summary>Partition at the median of the widest axis or prepare a single group of identical points.</summary>
    internal Split<T> Partition()
    {
        int axis = WidestAxis();
        if (axis >= 0) return new Split<T>(axis, PartitionAtMedian(axis));

        // All rows tie for every query, so we can sort their indices without moving coordinates.
        indices.Sort();
        return Split<T>.Coincident;
    }

    private int WidestAxis()
    {
        int widest = -1;
        double widestWidth = 0;
        double widestHalfWidth = 0;
        for (int axis = 0; axis < dimensions; axis++)
        {
            T min = coordinates[axis], max = min;
            for (int i = 1; i < indices.Length; i++)
            {
                T value = coordinates[i * dimensions + axis];
                if (value < min) min = value;
                if (value > max) max = value;
            }

            double width = Coordinate.Difference(max, min);
            if (double.IsPositiveInfinity(width))
            {
                // Only scale overflowing ranges. Halving tiny coordinates can erase a real split.
                double halfWidth = double.CreateChecked(max) * 0.5 - double.CreateChecked(min) * 0.5;
                if (halfWidth <= widestHalfWidth) continue;
                widestHalfWidth = halfWidth;
            }
            else if (width <= widestWidth) continue;

            widestWidth = width;
            widest = axis;
        }
        return widest;
    }

    /// <summary>
    /// Select the median without sorting either half. Equal coordinates may belong to both halves.
    /// </summary>
    private T PartitionAtMedian(int axis)
    {
        int median = indices.Length / 2;
        int start = 0, end = indices.Length - 1;
        while (start < end)
        {
            // Randomize the pivot to avoid depending on the input order. The median rank is fixed.
            T pivot = coordinates[Random.Shared.Next(start, end + 1) * dimensions + axis];
            int left = start, right = end;
            while (left <= right)
            {
                while (coordinates[left * dimensions + axis] < pivot) left++;
                while (coordinates[right * dimensions + axis] > pivot) right--;
                if (left <= right) Swap(left++, right--);
            }

            if (median <= right) end = right;
            else if (median >= left) start = left;
            else return pivot;
        }
        return coordinates[median * dimensions + axis];
    }

    private void Swap(int first, int second)
    {
        if (first == second) return;

        (indices[first], indices[second]) = (indices[second], indices[first]);
        var a = coordinates.Slice(first * dimensions, dimensions);
        var b = coordinates.Slice(second * dimensions, dimensions);
        for (int i = 0; i < dimensions; i++)
            (a[i], b[i]) = (b[i], a[i]);
    }
}
