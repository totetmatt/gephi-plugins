package org.gephi.plugins.forceatlasgpu;

/**
 * ForceAtlas2 settings, as read by {@link GpuForceAtlas2} at each run.
 */
final class ForceAtlas2Settings {

    /** Smallest and largest quadtree depth, the finest grid is 2^depth cells wide. */
    static final int MIN_DEPTH = 1;
    static final int MAX_DEPTH = 12;
    static final double MIN_THETA = 0.25;
    static final double MAX_THETA = 1.0;

    double scalingRatio = 2.0;
    double gravity = 1.0;
    boolean strongGravityMode = false;
    boolean linLogMode = false;
    boolean outboundAttractionDistribution = false;
    double edgeWeightInfluence = 1.0;
    double slowDown = 1.0;
    double maxForce = 1000.0;
    /** Quadtree approximation of the repulsion, exact O(n²) repulsion otherwise. */
    boolean approximateRepulsion = true;
    double theta = 1.0;
    /** Quadtree depth, 0 picks one from the nodes count. */
    int quadTreeDepth = 0;

    /**
     * Returns the depth used for {@code nodesCount} nodes: the given one, or one giving roughly one
     * finest-level cell per node.
     */
    int resolveDepth(int nodesCount) {
        if (quadTreeDepth > 0) {
            return Math.max(MIN_DEPTH, Math.min(MAX_DEPTH, quadTreeDepth));
        }
        double log2 = Math.log(Math.max(nodesCount, 2)) / Math.log(2);
        return Math.max(3, Math.min(11, (int) Math.ceil(log2 / 2)));
    }

    /**
     * Returns how many cells away (Chebyshev distance) a cell must be to be used as a single body,
     * the uniform-grid equivalent of the Barnes-Hut size / distance &lt; theta test.
     */
    int resolveRing() {
        double clamped = Math.max(MIN_THETA, Math.min(MAX_THETA, theta));
        return Math.max(1, (int) Math.ceil(1.0 / clamped));
    }
}
