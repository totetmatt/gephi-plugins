/*
 * ForceAtlas2, computed on the GPU with OpenCL 1.2.
 *
 * Port of the WebGL2 implementation of @sigma/layout-fa2-gpu (sigma.js, MIT license):
 * - node positions live in two ping-pong buffers, each iteration reads one and writes the other;
 * - repulsion is approximated with a complete quadtree stored as a stack of uniform grids, one per
 *   level, rebuilt on the GPU at each iteration (bounding box reduction, splat of the nodes into
 *   the finest grid, then summing each 2x2 block into the coarser level);
 * - speed is adapted per node (convergence, swinging and traction), as in sigma.js.
 *
 * Only OpenCL 1.2 core features are used (32-bit global integer atomics, no double precision), so
 * the same code runs on NVIDIA drivers and on Apple Silicon.
 *
 * WG_SIZE (the reduction work-group size) is defined when the program is built.
 */

#define FLOAT_MAX 3.402823466e38f

/* Grid level `level` is a (2^(level+1)) x (2^(level+1)) grid, levels are stored one after the
 * other, so level `level` starts after sum(4^(k+1), k < level) cells. */
inline int levelOffset(int level) {
    return ((1 << (2 * (level + 1))) - 4) / 3;
}

/* Position of p in the square bounding box, in [0, 1[. The splat and the force kernels use this
 * same function, so a node always falls in the same cell in both. */
inline float2 relativePosition(float2 p, float4 bounds, float* side) {
    float2 center = (float2)((bounds.x + bounds.y) * 0.5f, (bounds.z + bounds.w) * 0.5f);
    float s = fmax(fmax(bounds.y - bounds.x, bounds.w - bounds.z), 1e-6f);
    *side = s;
    return clamp((p - center) / s + 0.5f, 0.0f, 0.999999f);
}

inline void atomicAddFloat(volatile __global float* address, float value) {
    union { unsigned int u; float f; } expected, next, current;
    current.f = *address;
    do {
        expected.f = current.f;
        next.f = expected.f + value;
        current.u = atomic_cmpxchg((volatile __global unsigned int*) address, expected.u, next.u);
    } while (current.u != expected.u);
}

inline float4 mergeBounds(float4 a, float4 b) {
    return (float4)(fmin(a.x, b.x), fmax(a.y, b.y), fmin(a.z, b.z), fmax(a.w, b.w));
}

/* Bounding box, first pass: each work-group reduces a strided slice of the nodes to one
 * (xMin, xMax, yMin, yMax) value. */
__kernel void boundsPartial(__global const float2* positions, const int nodesCount,
                            __global float4* partials) {
    __local float4 scratch[WG_SIZE];
    int lid = get_local_id(0);
    float4 result = (float4)(FLOAT_MAX, -FLOAT_MAX, FLOAT_MAX, -FLOAT_MAX);
    for (int i = get_global_id(0); i < nodesCount; i += get_global_size(0)) {
        float2 p = positions[i];
        result = mergeBounds(result, (float4)(p.x, p.x, p.y, p.y));
    }
    scratch[lid] = result;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = WG_SIZE / 2; stride > 0; stride >>= 1) {
        if (lid < stride) {
            scratch[lid] = mergeBounds(scratch[lid], scratch[lid + stride]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        partials[get_group_id(0)] = scratch[0];
    }
}

/* Bounding box, second pass, run as a single work-group. */
__kernel void boundsFinal(__global const float4* partials, const int partialsCount,
                          __global float4* bounds) {
    __local float4 scratch[WG_SIZE];
    int lid = get_local_id(0);
    float4 result = (float4)(FLOAT_MAX, -FLOAT_MAX, FLOAT_MAX, -FLOAT_MAX);
    for (int i = lid; i < partialsCount; i += WG_SIZE) {
        result = mergeBounds(result, partials[i]);
    }
    scratch[lid] = result;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = WG_SIZE / 2; stride > 0; stride >>= 1) {
        if (lid < stride) {
            scratch[lid] = mergeBounds(scratch[lid], scratch[lid + stride]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        bounds[0] = scratch[0];
    }
}

__kernel void clearGrid(__global float4* grid, const int cellsCount) {
    int i = get_global_id(0);
    if (i < cellsCount) {
        grid[i] = (float4)(0.0f);
    }
}

/* Adds each node to its cell of the finest level: (sum(x * mass), sum(y * mass), sum(mass)). */
__kernel void splat(__global const float2* positions, __global const float* masses,
                    const int nodesCount, __global const float4* bounds, const int depth,
                    __global float* grid) {
    int i = get_global_id(0);
    if (i >= nodesCount) {
        return;
    }
    float side;
    float2 p = positions[i];
    float2 relative = relativePosition(p, bounds[0], &side);
    int gridSize = 1 << depth;
    int2 cell = convert_int2(floor(relative * (float) gridSize));
    int index = (levelOffset(depth - 1) + cell.y * gridSize + cell.x) * 4;
    float mass = masses[i];
    atomicAddFloat(&grid[index], p.x * mass);
    atomicAddFloat(&grid[index + 1], p.y * mass);
    atomicAddFloat(&grid[index + 2], mass);
}

/* Fills level `level` by summing the 2x2 blocks of level `level + 1`. */
__kernel void reduceLevel(__global float4* grid, const int level) {
    int gridSize = 1 << (level + 1);
    int i = get_global_id(0);
    if (i >= gridSize * gridSize) {
        return;
    }
    int x = i % gridSize;
    int y = i / gridSize;
    int childSize = gridSize * 2;
    int child = levelOffset(level + 1) + (2 * y) * childSize + 2 * x;
    grid[levelOffset(level) + i] = grid[child] + grid[child + 1]
            + grid[child + childSize] + grid[child + childSize + 1];
}

/* One ForceAtlas2 iteration for one node. */
__kernel void forceAtlas2(__global const float2* positionsIn, __global float2* positionsOut,
                          __global float4* movements, __global const float* masses,
                          __global const int* fixedFlags, __global const int2* adjacency,
                          __global const int* neighbors, __global const float* weights,
                          __global const float4* bounds, __global const float4* grid,
                          const int nodesCount, const int approximate, const int depth,
                          const int ring, const float scalingRatio, const float gravity,
                          const int strongGravityMode, const int linLogMode,
                          const int outboundAttractionDistribution,
                          const float outboundAttCompensation, const float edgeWeightInfluence,
                          const float slowDown, const float maxForce) {
    int i = get_global_id(0);
    if (i >= nodesCount) {
        return;
    }

    float2 position = positionsIn[i];
    float4 movement = movements[i];
    float convergence = movement.z;
    float mass = masses[i];

    /* A fixed node keeps its position but still repulses and attracts the others. Its inertia is
     * reset so that it restarts gently once released. */
    if (fixedFlags[i] != 0) {
        positionsOut[i] = position;
        movements[i] = (float4)(0.0f, 0.0f, convergence, 0.0f);
        return;
    }

    float2 force = (float2)(0.0f);

    /* REPULSION */
    if (approximate != 0) {
        /* For each level, cells more than `ring` cells away from the node's cell (and not already
         * accounted for at a coarser level) act as single bodies. At the finest level, the
         * remaining neighborhood is used too, minus the node's own contribution to its cell. */
        float side;
        float2 relative = relativePosition(position, bounds[0], &side);
        for (int level = 0; level < depth; level++) {
            int gridSize = 1 << (level + 1);
            int offset = levelOffset(level);
            int2 cell = convert_int2(floor(relative * (float) gridSize));
            int2 blockMin = (cell / 2 - ring) * 2;
            bool finest = level == depth - 1;
            float minDistance = side / (float) gridSize * 0.01f;
            float minDistanceSquare = minDistance * minDistance;
            for (int bi = 0; bi < 4 * ring + 2; bi++) {
                for (int bj = 0; bj < 4 * ring + 2; bj++) {
                    int2 other = blockMin + (int2)(bi, bj);
                    if (other.x < 0 || other.y < 0 || other.x >= gridSize || other.y >= gridSize) {
                        continue;
                    }
                    bool neighbor = abs(other.x - cell.x) <= ring && abs(other.y - cell.y) <= ring;
                    if (neighbor && !finest) {
                        continue;
                    }
                    float4 data = grid[offset + other.y * gridSize + other.x];
                    float2 massSum = data.xy;
                    float cellMass = data.z;
                    if (finest && other.x == cell.x && other.y == cell.y) {
                        massSum -= position * mass;
                        cellMass -= mass;
                    }
                    if (cellMass <= 0.0f) {
                        continue;
                    }
                    float2 diff = position - massSum / cellMass;
                    /* Distances below a fraction of the cell side are float quantization noise
                     * (e.g. the residue of the subtraction above): flooring them bounds the
                     * force. */
                    float distanceSquare = fmax(dot(diff, diff), minDistanceSquare);
                    force += diff * (scalingRatio * mass * cellMass / distanceSquare);
                }
            }
        }
    } else {
        for (int j = 0; j < nodesCount; j++) {
            float2 diff = position - positionsIn[j];
            float distanceSquare = dot(diff, diff);
            if (j != i && distanceSquare > 0.0f) {
                force += diff * (scalingRatio * mass * masses[j] / distanceSquare);
            }
        }
    }

    /* GRAVITY, towards the origin */
    float distanceToCenter = length(position);
    if (distanceToCenter > 0.0f) {
        float gravityFactor = strongGravityMode != 0
                ? mass * gravity
                : mass * gravity / distanceToCenter;
        force -= position * gravityFactor;
    }

    /* ATTRACTION */
    float attractionCoefficient = outboundAttractionDistribution != 0 ? outboundAttCompensation : 1.0f;
    int2 range = adjacency[i];
    for (int k = range.x; k < range.x + range.y; k++) {
        float weight = weights[k];
        float influence = edgeWeightInfluence == 0.0f ? 1.0f
                : (edgeWeightInfluence == 1.0f ? weight : pow(weight, edgeWeightInfluence));
        float2 diff = position - positionsIn[neighbors[k]];
        float factor;
        if (linLogMode != 0) {
            float d = length(diff);
            factor = d > 0.0f ? -attractionCoefficient * influence * log(1.0f + d) / d : 0.0f;
        } else {
            factor = -attractionCoefficient * influence;
        }
        if (outboundAttractionDistribution != 0) {
            factor /= mass;
        }
        force += diff * factor;
    }

    /* APPLY FORCES, with a per-node adaptive speed. The clamped force is used everywhere below. */
    float forceNorm = length(force);
    if (forceNorm > maxForce) {
        force *= maxForce / forceNorm;
    }
    float forceSquare = dot(force, force);
    float2 oldForce = movement.xy;
    float swinging = mass * length(oldForce - force);
    float swingingFactor = 1.0f / (1.0f + sqrt(swinging));
    float traction = length(oldForce + force) / 2.0f;
    float speed = convergence * log(1.0f + traction) * swingingFactor;
    float nextConvergence = fmin(1.0f, sqrt(speed * forceSquare * swingingFactor));

    float2 next = position + force * speed / slowDown;
    if (!isfinite(next.x) || !isfinite(next.y)) {
        next = position;
        force = (float2)(0.0f);
        nextConvergence = convergence;
    }
    positionsOut[i] = next;
    movements[i] = (float4)(force.x, force.y, nextConvergence, 0.0f);
}
