using System.Numerics;
using System.Runtime.CompilerServices;

namespace RaCoNN.KDTrees;

internal readonly record struct Neighbor(int Index, double Distance)
{
    internal bool IsCloserThan(Neighbor other) =>
        Distance < other.Distance || (Distance == other.Distance && Index < other.Index);
}

/// <summary>
/// Keeps the closest points seen so far. Once full, the farthest point bounds the remaining search.
/// </summary>
internal ref struct NearestPoints
{
    private readonly Span<Neighbor> points;
    private int count;

    internal double Limit { get; private set; }

    internal NearestPoints(Span<Neighbor> points, double radius)
    {
        this.points = points;
        Limit = radius;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal bool TryAdd(int index, double distance)
    {
        if (distance > Limit) return false;

        var candidate = new Neighbor(index, distance);
        if (count < points.Length)
        {
            points[count++] = candidate;
            if (count < points.Length) return true;
            BuildHeap();
        }
        else
        {
            if (!candidate.IsCloserThan(points[0])) return false;
            SiftDown(0, candidate);
        }
        Limit = points[0].Distance;
        return true;
    }

    /// <summary>Consume the candidates, draining the max-heap into the result buffers from the end.</summary>
    internal int WriteResults<T>(Span<int> indices, Span<T> distances) where T : INumber<T>
    {
        int written = count;
        if (count < points.Length) BuildHeap();
        while (count > 0)
        {
            var farthest = points[0];
            count--;
            indices[count] = farthest.Index;
            if (!distances.IsEmpty) distances[count] = T.CreateTruncating(farthest.Distance);
            if (count > 0) SiftDown(0, points[count]);
        }
        return written;
    }

    private void BuildHeap()
    {
        for (int i = count / 2 - 1; i >= 0; i--)
            SiftDown(i, points[i]);
    }

    private void SiftDown(int position, Neighbor point)
    {
        while (position < count / 2)
        {
            int child = 2 * position + 1;
            if (child + 1 < count && points[child].IsCloserThan(points[child + 1])) child++;
            if (!point.IsCloserThan(points[child])) break;
            points[position] = points[child];
            position = child;
        }
        points[position] = point;
    }
}
