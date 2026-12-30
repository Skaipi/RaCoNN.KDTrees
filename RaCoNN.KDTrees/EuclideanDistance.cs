using System.Numerics;
using System.Runtime.CompilerServices;

namespace RaCoNN.KDTrees;

internal static class Coordinate
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static double Difference<T>(T a, T b) where T : INumber<T>
    {
        // Widen binary floats before subtraction. Opposite signs can overflow a native difference.
        if (typeof(T) == typeof(double) || typeof(T) == typeof(float) || typeof(T) == typeof(Half) ||
            T.IsNegative(a) != T.IsNegative(b))
            return double.CreateChecked(a) - double.CreateChecked(b);

        // Adjacent large integers or decimals can round to the same double. Subtract first,
        // putting the larger value first so the difference also fits unsigned types.
        return a >= b ? double.CreateChecked(a - b) : -double.CreateChecked(b - a);
    }
}

internal static class EuclideanDistance
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static double Compute<T>(ReadOnlySpan<T> a, ReadOnlySpan<T> b) where T : INumber<T>
    {
        if (a.Length == 1) return Math.Abs(Coordinate.Difference(a[0], b[0]));

        double sum = SumOfSquares(a, b, 1);
        return double.IsNormal(sum) ? Math.Sqrt(sum) : ScaledDistance(a, b);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double SumOfSquares<T>(ReadOnlySpan<T> a, ReadOnlySpan<T> b, double scale)
        where T : INumber<T>
    {
        double x = Coordinate.Difference(a[0], b[0]) / scale;
        double y = Coordinate.Difference(a[1], b[1]) / scale;
        double sum = x * x + y * y;
        if (a.Length == 2) return sum;

        double correction = SumError(x * x, y * y, sum);
        for (int i = 2; i < a.Length; i++)
        {
            double difference = Coordinate.Difference(a[i], b[i]) / scale;
            double square = difference * difference;
            double next = sum + square;
            correction += SumError(sum, square, next);
            sum = next;
        }
        return sum + correction;
    }

    // Neumaier summation recovers the part of the smaller term lost to rounding.
    private static double SumError(double a, double b, double sum) =>
        (double.MaxNative(a, b) - sum) + double.MinNative(a, b);

    // A representable distance can have a square that overflows or rounds to zero.
    private static double ScaledDistance<T>(ReadOnlySpan<T> a, ReadOnlySpan<T> b) where T : INumber<T>
    {
        double scale = 0;
        for (int i = 0; i < a.Length; i++)
        {
            double difference = Coordinate.Difference(a[i], b[i]);
            scale = double.MaxNative(scale, Math.Abs(difference));
        }
        if (scale == 0 || double.IsPositiveInfinity(scale)) return scale;

        return scale * Math.Sqrt(SumOfSquares(a, b, scale));
    }
}
