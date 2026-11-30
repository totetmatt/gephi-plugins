package org.gephi.plugins.forceatlasgpu;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

import java.util.Random;
import org.junit.After;
import org.junit.Assume;
import org.junit.Before;
import org.junit.Test;

/**
 * Runs the OpenCL kernels on the machine's GPU. Skipped when the machine has no OpenCL GPU.
 */
public class GpuForceAtlas2Test {

    private GpuForceAtlas2 engine;

    @Before
    public void setUp() {
        GpuContext gpu;
        try {
            gpu = GpuContext.get();
        } catch (GpuUnavailableException ex) {
            Assume.assumeNoException("No OpenCL GPU on this machine", ex);
            return;
        }
        engine = new GpuForceAtlas2(gpu);
    }

    @After
    public void tearDown() {
        if (engine != null) {
            engine.close();
        }
    }

    @Test
    public void exactRepulsionMatchesReferenceImplementation() {
        for (boolean linLog : new boolean[]{false, true}) {
            for (boolean outbound : new boolean[]{false, true}) {
                for (boolean strongGravity : new boolean[]{false, true}) {
                    ForceAtlas2Settings settings = new ForceAtlas2Settings();
                    settings.approximateRepulsion = false;
                    settings.linLogMode = linLog;
                    settings.outboundAttractionDistribution = outbound;
                    settings.strongGravityMode = strongGravity;
                    settings.edgeWeightInfluence = 0.5;
                    TestGraph graph = TestGraph.random(300, 900, 42);
                    assertMatchesReference(graph, settings, 1, 1e-5f, 1e-5f);
                    // The second iteration amplifies float rounding differences through swinging,
                    // more on GPUs whose math functions round differently from Java (e.g. NVIDIA).
                    // A wrong inertia or convergence would put most nodes off, not a few.
                    assertMatchesReference(graph, settings, 2, 2e-4f, 1e-2f);
                }
            }
        }
    }

    @Test
    public void approximateRepulsionStaysCloseToExactRepulsion() {
        TestGraph graph = TestGraph.random(2000, 6000, 7);
        ForceAtlas2Settings exact = new ForceAtlas2Settings();
        exact.approximateRepulsion = false;
        float[] expected = run(graph, exact, 1);

        ForceAtlas2Settings approximate = new ForceAtlas2Settings();
        approximate.approximateRepulsion = true;
        approximate.theta = 0.5;
        float[] actual = run(graph, approximate, 1);

        double displacementError = 0;
        double displacement = 0;
        for (int i = 0; i < expected.length; i++) {
            displacementError += Math.abs(actual[i] - expected[i]);
            displacement += Math.abs(expected[i] - graph.positions[i]);
        }
        assertTrue("Approximation error " + displacementError + " for a displacement of " + displacement,
                displacementError < 0.2 * displacement);
    }

    @Test
    public void separatesTwoClusters() {
        for (boolean approximate : new boolean[]{false, true}) {
            TestGraph graph = TestGraph.twoCliques(40, 3);
            ForceAtlas2Settings settings = new ForceAtlas2Settings();
            settings.approximateRepulsion = approximate;
            settings.scalingRatio = 10;
            float[] result = run(graph, settings, 500);

            double intra = 0;
            double inter = 0;
            int intraCount = 0;
            int interCount = 0;
            for (int i = 0; i < 80; i++) {
                for (int j = i + 1; j < 80; j++) {
                    double d = Math.hypot(result[2 * i] - result[2 * j], result[2 * i + 1] - result[2 * j + 1]);
                    if ((i < 40) == (j < 40)) {
                        intra += d;
                        intraCount++;
                    } else {
                        inter += d;
                        interCount++;
                    }
                }
            }
            intra /= intraCount;
            inter /= interCount;
            assertTrue("approximate=" + approximate + ": intra " + intra + ", inter " + inter, inter > 2 * intra);
        }
    }

    @Test
    public void fixedNodesDontMove() {
        TestGraph graph = TestGraph.random(500, 1500, 3);
        engine.setGraph(graph.masses, graph.adjacency, graph.neighbors, graph.weights, graph.positions);
        int[] fixed = new int[500];
        fixed[0] = 1;
        fixed[123] = 1;
        engine.writeFixed(fixed);
        engine.iterate(50, new ForceAtlas2Settings());
        float[] result = new float[1000];
        engine.readPositions(result);
        assertEquals(graph.positions[0], result[0], 0f);
        assertEquals(graph.positions[1], result[1], 0f);
        assertEquals(graph.positions[246], result[246], 0f);
        assertEquals(graph.positions[247], result[247], 0f);
        assertTrue(result[2] != graph.positions[2] || result[3] != graph.positions[3]);
    }

    @Test
    public void handlesGraphsWithoutEdgesOrNodes() {
        engine.setGraph(new float[0], new int[0], new int[0], new float[0], new float[0]);
        engine.iterate(5, new ForceAtlas2Settings());

        float[] positions = {0f, 0f, 1f, 1f, -1f, 2f};
        engine.setGraph(new float[]{1, 1, 1}, new int[6], new int[0], new float[0], positions);
        engine.iterate(20, new ForceAtlas2Settings());
        float[] result = new float[6];
        engine.readPositions(result);
        for (float value : result) {
            assertTrue(Float.isFinite(value));
        }
    }

    private float[] run(TestGraph graph, ForceAtlas2Settings settings, int iterations) {
        engine.setGraph(graph.masses, graph.adjacency, graph.neighbors, graph.weights, graph.positions);
        engine.iterate(iterations, settings);
        float[] result = new float[graph.positions.length];
        engine.readPositions(result);
        return result;
    }

    /**
     * Checks the GPU against {@link ReferenceForceAtlas2}, with tolerances relative to the largest
     * displacement: one for 95% of the coordinates, one for all of them.
     */
    private void assertMatchesReference(TestGraph graph, ForceAtlas2Settings settings, int iterations,
            float typicalTolerance, float maxTolerance) {
        float[] actual = run(graph, settings, iterations);
        float[] expected = ReferenceForceAtlas2.run(graph, settings, iterations);
        // Float rounding differences grow with the displacement, and the first iterations of
        // ForceAtlas2 make large moves
        float maxDisplacement = 0f;
        for (int i = 0; i < expected.length; i++) {
            maxDisplacement = Math.max(maxDisplacement, Math.abs(expected[i] - graph.positions[i]));
        }
        float[] errors = new float[expected.length];
        for (int i = 0; i < expected.length; i++) {
            assertEquals("coordinate " + i, expected[i], actual[i], 1e-3f + maxTolerance * maxDisplacement);
            errors[i] = Math.abs(expected[i] - actual[i]);
        }
        java.util.Arrays.sort(errors);
        float typicalError = errors[(int) (0.95 * (errors.length - 1))];
        assertTrue("95th percentile error " + typicalError + " for a max displacement of " + maxDisplacement
                + " after " + iterations + " iterations",
                typicalError <= 1e-3f + typicalTolerance * maxDisplacement);
    }

    /** Graph arrays in the format of {@link GpuForceAtlas2#setGraph}. */
    static final class TestGraph {

        float[] masses;
        int[] adjacency;
        int[] neighbors;
        float[] weights;
        float[] positions;

        static TestGraph random(int nodes, int edges, long seed) {
            Random random = new Random(seed);
            int[][] list = new int[edges][];
            for (int e = 0; e < edges; e++) {
                int s = random.nextInt(nodes);
                int t = random.nextInt(nodes - 1);
                list[e] = new int[]{s, t >= s ? t + 1 : t};
            }
            return build(nodes, list, random, true);
        }

        static TestGraph twoCliques(int size, long seed) {
            int[][] list = new int[size * (size - 1) + 1][];
            int k = 0;
            for (int offset = 0; offset <= size; offset += size) {
                for (int i = 0; i < size; i++) {
                    for (int j = i + 1; j < size; j++) {
                        list[k++] = new int[]{offset + i, offset + j};
                    }
                }
            }
            list[k] = new int[]{0, size};
            return build(2 * size, list, new Random(seed), false);
        }

        private static TestGraph build(int nodes, int[][] edges, Random random, boolean randomWeights) {
            TestGraph graph = new TestGraph();
            int[] degrees = new int[nodes];
            for (int[] edge : edges) {
                degrees[edge[0]]++;
                degrees[edge[1]]++;
            }
            graph.masses = new float[nodes];
            graph.adjacency = new int[2 * nodes];
            graph.positions = new float[2 * nodes];
            int offset = 0;
            for (int i = 0; i < nodes; i++) {
                graph.masses[i] = 1 + degrees[i];
                graph.adjacency[2 * i] = offset;
                graph.adjacency[2 * i + 1] = degrees[i];
                offset += degrees[i];
                graph.positions[2 * i] = (random.nextFloat() - 0.5f) * 1000f;
                graph.positions[2 * i + 1] = (random.nextFloat() - 0.5f) * 1000f;
            }
            graph.neighbors = new int[offset];
            graph.weights = new float[offset];
            int[] fill = new int[nodes];
            for (int[] edge : edges) {
                float weight = randomWeights ? 0.5f + random.nextFloat() * 2f : 1f;
                int k = graph.adjacency[2 * edge[0]] + fill[edge[0]]++;
                graph.neighbors[k] = edge[1];
                graph.weights[k] = weight;
                k = graph.adjacency[2 * edge[1]] + fill[edge[1]]++;
                graph.neighbors[k] = edge[0];
                graph.weights[k] = weight;
            }
            return graph;
        }
    }
}
