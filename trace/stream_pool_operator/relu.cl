__kernel void relu(__global const float *x, __global float *y, int offset) {
    const size_t i = get_global_id(0);
    y[i + offset] = fmax(x[i], 0.0f);
}
