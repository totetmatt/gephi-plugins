package org.gephi.plugins.forceatlasgpu;

/**
 * CPU implementation of the iteration of {@code forceatlas2.cl} with an exact repulsion, in float
 * precision, to check the kernel's results.
 */
final class ReferenceForceAtlas2 {

    private ReferenceForceAtlas2() {
    }

    static float[] run(GpuForceAtlas2Test.TestGraph graph, ForceAtlas2Settings settings, int iterations) {
        int n = graph.masses.length;
        float[] positions = graph.positions.clone();
        float[] next = new float[2 * n];
        float[] oldForces = new float[2 * n];
        float[] convergences = new float[n];
        java.util.Arrays.fill(convergences, 1f);
        float compensation = 0;
        for (float mass : graph.masses) {
            compensation += mass;
        }
        compensation /= n;

        float scalingRatio = (float) settings.scalingRatio;
        float gravity = (float) settings.gravity;
        float influenceExponent = (float) settings.edgeWeightInfluence;
        float slowDown = (float) settings.slowDown;
        float maxForce = (float) settings.maxForce;

        for (int iteration = 0; iteration < iterations; iteration++) {
            for (int i = 0; i < n; i++) {
                float x = positions[2 * i];
                float y = positions[2 * i + 1];
                float mass = graph.masses[i];
                float fx = 0;
                float fy = 0;

                for (int j = 0; j < n; j++) {
                    float dx = x - positions[2 * j];
                    float dy = y - positions[2 * j + 1];
                    float d2 = dx * dx + dy * dy;
                    if (j != i && d2 > 0) {
                        float factor = scalingRatio * mass * graph.masses[j] / d2;
                        fx += dx * factor;
                        fy += dy * factor;
                    }
                }

                float distanceToCenter = (float) Math.sqrt(x * x + y * y);
                if (distanceToCenter > 0) {
                    float factor = settings.strongGravityMode ? mass * gravity : mass * gravity / distanceToCenter;
                    fx -= x * factor;
                    fy -= y * factor;
                }

                float coefficient = settings.outboundAttractionDistribution ? compensation : 1f;
                int start = graph.adjacency[2 * i];
                int end = start + graph.adjacency[2 * i + 1];
                for (int k = start; k < end; k++) {
                    float weight = graph.weights[k];
                    float influence = influenceExponent == 0f ? 1f
                            : (influenceExponent == 1f ? weight : (float) Math.pow(weight, influenceExponent));
                    int other = graph.neighbors[k];
                    float dx = x - positions[2 * other];
                    float dy = y - positions[2 * other + 1];
                    float factor;
                    if (settings.linLogMode) {
                        float d = (float) Math.sqrt(dx * dx + dy * dy);
                        factor = d > 0 ? -coefficient * influence * (float) Math.log(1 + d) / d : 0f;
                    } else {
                        factor = -coefficient * influence;
                    }
                    if (settings.outboundAttractionDistribution) {
                        factor /= mass;
                    }
                    fx += dx * factor;
                    fy += dy * factor;
                }

                float force = (float) Math.sqrt(fx * fx + fy * fy);
                if (force > maxForce) {
                    fx *= maxForce / force;
                    fy *= maxForce / force;
                }
                float forceSquare = fx * fx + fy * fy;
                float ox = oldForces[2 * i];
                float oy = oldForces[2 * i + 1];
                float swinging = mass * (float) Math.sqrt((ox - fx) * (ox - fx) + (oy - fy) * (oy - fy));
                float swingingFactor = 1f / (1f + (float) Math.sqrt(swinging));
                float traction = (float) Math.sqrt((ox + fx) * (ox + fx) + (oy + fy) * (oy + fy)) / 2f;
                float speed = convergences[i] * (float) Math.log(1 + traction) * swingingFactor;
                convergences[i] = Math.min(1f, (float) Math.sqrt(speed * forceSquare * swingingFactor));
                oldForces[2 * i] = fx;
                oldForces[2 * i + 1] = fy;
                next[2 * i] = x + fx * speed / slowDown;
                next[2 * i + 1] = y + fy * speed / slowDown;
            }
            float[] swap = positions;
            positions = next;
            next = swap;
        }
        return positions;
    }
}
