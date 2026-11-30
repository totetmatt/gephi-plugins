package org.gephi.plugins.forceatlasgpu;

import java.awt.GraphicsEnvironment;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.logging.Level;
import java.util.logging.Logger;
import org.gephi.graph.api.Edge;
import org.gephi.graph.api.Graph;
import org.gephi.graph.api.GraphModel;
import org.gephi.graph.api.GraphObserver;
import org.gephi.graph.api.GraphView;
import org.gephi.graph.api.Node;
import org.gephi.layout.spi.Layout;
import org.gephi.layout.spi.LayoutBuilder;
import org.gephi.layout.spi.LayoutProperty;
import org.jocl.CLException;
import org.openide.DialogDisplayer;
import org.openide.NotifyDescriptor;
import org.openide.util.NbBundle;

/**
 * ForceAtlas2 layout computed on the GPU, with OpenCL.
 * <p>
 * Each step uploads the positions the user changed and the fixed flags, runs
 * {@link #getIterationsPerStep()} iterations on the GPU, and copies the positions back to the
 * graph. There is no CPU fallback: without a usable GPU the layout doesn't run.
 */
public class ForceAtlasGPU implements Layout {

    private static final Logger LOGGER = Logger.getLogger(ForceAtlasGPU.class.getName());

    private final LayoutBuilder builder;
    private final ForceAtlas2Settings settings = new ForceAtlas2Settings();
    private int iterationsPerStep = 10;

    private GraphModel graphModel;
    private GraphObserver observer;
    private GraphView view;
    private GpuForceAtlas2 engine;
    private boolean canRun;

    /** Statistics of the current run, logged when it ends. */
    private long runStart;
    private long gpuNanos;
    private long steps;

    private Node[] nodes = new Node[0];
    /** Positions and fixed flags as last uploaded to or read from the GPU. */
    private float[] positions = new float[0];
    private int[] fixed = new int[0];

    public ForceAtlasGPU(LayoutBuilder builder) {
        this.builder = builder;
    }

    @Override
    public void setGraphModel(GraphModel graphModel) {
        this.graphModel = graphModel;
    }

    @Override
    public void initAlgo() {
        canRun = false;
        if (graphModel == null) {
            return;
        }
        try {
            if (engine == null) {
                engine = new GpuForceAtlas2(GpuContext.get());
            }
        } catch (GpuUnavailableException ex) {
            reportUnavailable(ex);
            return;
        } catch (CLException ex) {
            reportFailure(ex);
            return;
        }
        Graph graph = graphModel.getGraphVisible();
        observe(graph);
        graph.readLock();
        try {
            uploadGraph(graph);
        } catch (CLException ex) {
            reportFailure(ex);
            return;
        } finally {
            graph.readUnlock();
        }
        canRun = true;
        runStart = System.nanoTime();
        gpuNanos = 0;
        steps = 0;
        LOGGER.log(Level.INFO, "ForceAtlas GPU started on {0}: {1} nodes, {2} repulsion, {3} iterations per step",
                new Object[]{engine.getDeviceName(), engine.getNodesCount(),
                    settings.approximateRepulsion ? "approximate" : "exact", iterationsPerStep});
    }

    @Override
    public void goAlgo() {
        if (!canRun) {
            return;
        }
        Graph graph = graphModel.getGraphVisible();
        boolean changed = graph.getView() != view || observer == null || observer.isDestroyed()
                || observer.hasGraphChanged();
        if (changed) {
            observe(graph);
        }
        graph.readLock();
        try {
            if (changed) {
                uploadGraph(graph);
            }
            syncFromGraph();
            long start = System.nanoTime();
            engine.iterate(iterationsPerStep, settings);
            engine.readPositions(positions);
            gpuNanos += System.nanoTime() - start;
            steps++;
            for (int i = 0; i < nodes.length; i++) {
                float x = positions[2 * i];
                float y = positions[2 * i + 1];
                if (fixed[i] == 0 && Float.isFinite(x) && Float.isFinite(y)) {
                    nodes[i].setX(x);
                    nodes[i].setY(y);
                }
            }
        } catch (CLException ex) {
            reportFailure(ex);
        } finally {
            graph.readUnlock();
        }
    }

    /**
     * Starts observing {@code graph}'s structure. Creating an observer takes the write lock, so this
     * is called without holding the read lock, before reading the graph.
     */
    private void observe(Graph graph) {
        if (observer != null && !observer.isDestroyed()) {
            observer.destroy();
        }
        observer = graphModel.createGraphObserver(graph, false);
        view = graph.getView();
    }

    /** Reads the visible graph into GPU buffers, resetting the nodes' speed and inertia. */
    private void uploadGraph(Graph graph) {
        nodes = graph.getNodes().toArray();
        int count = nodes.length;
        Map<Node, Integer> indices = new HashMap<>(count * 2);
        for (int i = 0; i < count; i++) {
            indices.put(nodes[i], i);
        }

        int[] degrees = new int[count];
        Edge[] edges = graph.getEdges().toArray();
        int[] sources = new int[edges.length];
        int[] targets = new int[edges.length];
        float[] edgeWeights = new float[edges.length];
        int entries = 0;
        for (int e = 0; e < edges.length; e++) {
            Edge edge = edges[e];
            if (edge.isSelfLoop()) {
                sources[e] = -1;
                continue;
            }
            Integer source = indices.get(edge.getSource());
            Integer target = indices.get(edge.getTarget());
            if (source == null || target == null) {
                sources[e] = -1;
                continue;
            }
            sources[e] = source;
            targets[e] = target;
            edgeWeights[e] = (float) edge.getWeight(view);
            degrees[source]++;
            degrees[target]++;
            entries += 2;
        }

        int[] adjacency = new int[2 * count];
        int offset = 0;
        for (int i = 0; i < count; i++) {
            adjacency[2 * i] = offset;
            offset += degrees[i];
        }
        int[] fill = new int[count];
        int[] neighbors = new int[entries];
        float[] weights = new float[entries];
        for (int e = 0; e < edges.length; e++) {
            int source = sources[e];
            if (source < 0) {
                continue;
            }
            int target = targets[e];
            int k = adjacency[2 * source] + fill[source]++;
            neighbors[k] = target;
            weights[k] = edgeWeights[e];
            k = adjacency[2 * target] + fill[target]++;
            neighbors[k] = source;
            weights[k] = edgeWeights[e];
        }

        float[] masses = new float[count];
        positions = new float[2 * count];
        fixed = new int[count];
        for (int i = 0; i < count; i++) {
            adjacency[2 * i + 1] = degrees[i];
            masses[i] = 1 + graph.getDegree(nodes[i]);
            positions[2 * i] = nodes[i].x();
            positions[2 * i + 1] = nodes[i].y();
            fixed[i] = nodes[i].isFixed() ? 1 : 0;
        }
        engine.setGraph(masses, adjacency, neighbors, weights, positions);
        engine.writeFixed(fixed);
    }

    /** Uploads the positions and fixed flags, if the user changed them since the last step. */
    private void syncFromGraph() {
        boolean positionsChanged = false;
        boolean fixedChanged = false;
        for (int i = 0; i < nodes.length; i++) {
            Node node = nodes[i];
            float x = node.x();
            float y = node.y();
            if (x != positions[2 * i] || y != positions[2 * i + 1]) {
                positions[2 * i] = x;
                positions[2 * i + 1] = y;
                positionsChanged = true;
            }
            int f = node.isFixed() ? 1 : 0;
            if (f != fixed[i]) {
                fixed[i] = f;
                fixedChanged = true;
            }
        }
        if (positionsChanged) {
            engine.writePositions(positions);
        }
        if (fixedChanged) {
            engine.writeFixed(fixed);
        }
    }

    @Override
    public boolean canAlgo() {
        return canRun && graphModel != null;
    }

    @Override
    public void endAlgo() {
        if (canRun) {
            logRunSummary();
        }
        canRun = false;
        if (observer != null && !observer.isDestroyed()) {
            observer.destroy();
        }
        observer = null;
        view = null;
        nodes = new Node[0];
        positions = new float[0];
        fixed = new int[0];
        if (engine != null) {
            try {
                engine.close();
            } catch (CLException ex) {
                LOGGER.log(Level.WARNING, "Could not release the GPU resources", ex);
            }
            engine = null;
        }
    }

    private void logRunSummary() {
        double seconds = (System.nanoTime() - runStart) / 1e9;
        LOGGER.log(Level.INFO, "ForceAtlas GPU ran {0} steps ({1} iterations) in {2} s: {3} steps/s, "
                + "{4} ms per step on the GPU, {5}% of the time on the GPU", new Object[]{
                    steps, steps * iterationsPerStep, String.format("%.1f", seconds),
                    String.format("%.0f", seconds > 0 ? steps / seconds : 0),
                    String.format("%.2f", steps > 0 ? gpuNanos / 1e6 / steps : 0),
                    String.format("%.0f", seconds > 0 ? 100 * gpuNanos / 1e9 / seconds : 0)});
    }

    private void reportUnavailable(GpuUnavailableException ex) {
        LOGGER.log(Level.WARNING, "ForceAtlas GPU can't run: {0}", ex.getMessage());
        notifyUser(NbBundle.getMessage(ForceAtlasGPU.class, "ForceAtlasGPU.error.unavailable", ex.getMessage()));
    }

    private void reportFailure(CLException ex) {
        canRun = false;
        LOGGER.log(Level.SEVERE, "ForceAtlas GPU failed", ex);
        notifyUser(NbBundle.getMessage(ForceAtlasGPU.class, "ForceAtlasGPU.error.failed", ex.getMessage()));
    }

    private static void notifyUser(String message) {
        if (!GraphicsEnvironment.isHeadless()) {
            DialogDisplayer.getDefault().notifyLater(
                    new NotifyDescriptor.Message(message, NotifyDescriptor.WARNING_MESSAGE));
        }
    }

    @Override
    public LayoutProperty[] getProperties() {
        List<LayoutProperty> properties = new ArrayList<>();
        String tuning = message("ForceAtlasGPU.tuning");
        String behavior = message("ForceAtlasGPU.behavior");
        String performance = message("ForceAtlasGPU.performance");
        try {
            properties.add(property(Double.class, "scalingRatio", tuning, "getScalingRatio", "setScalingRatio"));
            properties.add(property(Boolean.class, "strongGravityMode", tuning, "isStrongGravityMode", "setStrongGravityMode"));
            properties.add(property(Double.class, "gravity", tuning, "getGravity", "setGravity"));
            properties.add(property(Double.class, "slowDown", tuning, "getSlowDown", "setSlowDown"));
            properties.add(property(Boolean.class, "outboundAttractionDistribution", behavior, "isOutboundAttractionDistribution", "setOutboundAttractionDistribution"));
            properties.add(property(Boolean.class, "linLogMode", behavior, "isLinLogMode", "setLinLogMode"));
            properties.add(property(Double.class, "edgeWeightInfluence", behavior, "getEdgeWeightInfluence", "setEdgeWeightInfluence"));
            properties.add(property(Boolean.class, "approximateRepulsion", performance, "isApproximateRepulsion", "setApproximateRepulsion"));
            properties.add(property(Double.class, "theta", performance, "getTheta", "setTheta"));
            properties.add(property(Integer.class, "quadTreeDepth", performance, "getQuadTreeDepth", "setQuadTreeDepth"));
            properties.add(property(Integer.class, "iterationsPerStep", performance, "getIterationsPerStep", "setIterationsPerStep"));
            properties.add(property(Double.class, "maxForce", performance, "getMaxForce", "setMaxForce"));
        } catch (NoSuchMethodException ex) {
            throw new IllegalStateException(ex);
        }
        return properties.toArray(new LayoutProperty[0]);
    }

    private LayoutProperty property(Class<?> type, String key, String category, String getter, String setter)
            throws NoSuchMethodException {
        return LayoutProperty.createProperty(this, type,
                message("ForceAtlasGPU." + key + ".name"), category,
                "ForceAtlasGPU." + key + ".name",
                message("ForceAtlasGPU." + key + ".desc"), getter, setter);
    }

    private static String message(String key) {
        return NbBundle.getMessage(ForceAtlasGPU.class, key);
    }

    @Override
    public void resetPropertiesValues() {
        int nodesCount = graphModel != null ? graphModel.getGraphVisible().getNodeCount() : 0;
        ForceAtlas2Settings defaults = new ForceAtlas2Settings();
        setScalingRatio(nodesCount >= 100 ? 2.0 : 10.0);
        setStrongGravityMode(defaults.strongGravityMode);
        setGravity(defaults.gravity);
        setSlowDown(defaults.slowDown);
        setOutboundAttractionDistribution(defaults.outboundAttractionDistribution);
        setLinLogMode(defaults.linLogMode);
        setEdgeWeightInfluence(defaults.edgeWeightInfluence);
        setApproximateRepulsion(nodesCount >= 10000);
        setTheta(defaults.theta);
        setQuadTreeDepth(defaults.quadTreeDepth);
        setIterationsPerStep(10);
        setMaxForce(defaults.maxForce);
    }

    @Override
    public LayoutBuilder getBuilder() {
        return builder;
    }

    public Double getScalingRatio() {
        return settings.scalingRatio;
    }

    public void setScalingRatio(Double value) {
        settings.scalingRatio = value;
    }

    public Boolean isStrongGravityMode() {
        return settings.strongGravityMode;
    }

    public void setStrongGravityMode(Boolean value) {
        settings.strongGravityMode = value;
    }

    public Double getGravity() {
        return settings.gravity;
    }

    public void setGravity(Double value) {
        settings.gravity = value;
    }

    public Double getSlowDown() {
        return settings.slowDown;
    }

    public void setSlowDown(Double value) {
        settings.slowDown = Math.max(value, 1e-3);
    }

    public Boolean isOutboundAttractionDistribution() {
        return settings.outboundAttractionDistribution;
    }

    public void setOutboundAttractionDistribution(Boolean value) {
        settings.outboundAttractionDistribution = value;
    }

    public Boolean isLinLogMode() {
        return settings.linLogMode;
    }

    public void setLinLogMode(Boolean value) {
        settings.linLogMode = value;
    }

    public Double getEdgeWeightInfluence() {
        return settings.edgeWeightInfluence;
    }

    public void setEdgeWeightInfluence(Double value) {
        settings.edgeWeightInfluence = value;
    }

    public Boolean isApproximateRepulsion() {
        return settings.approximateRepulsion;
    }

    public void setApproximateRepulsion(Boolean value) {
        settings.approximateRepulsion = value;
    }

    public Double getTheta() {
        return settings.theta;
    }

    public void setTheta(Double value) {
        settings.theta = Math.max(ForceAtlas2Settings.MIN_THETA, Math.min(ForceAtlas2Settings.MAX_THETA, value));
    }

    public Integer getQuadTreeDepth() {
        return settings.quadTreeDepth;
    }

    public void setQuadTreeDepth(Integer value) {
        settings.quadTreeDepth = value <= 0 ? 0 : Math.max(ForceAtlas2Settings.MIN_DEPTH,
                Math.min(ForceAtlas2Settings.MAX_DEPTH, value));
    }

    public Integer getIterationsPerStep() {
        return iterationsPerStep;
    }

    public void setIterationsPerStep(Integer value) {
        iterationsPerStep = Math.max(1, Math.min(1000, value));
    }

    public Double getMaxForce() {
        return settings.maxForce;
    }

    public void setMaxForce(Double value) {
        settings.maxForce = Math.max(value, 1e-3);
    }
}
