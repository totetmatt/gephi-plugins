package org.gephi.plugins.forceatlasgpu;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import org.gephi.graph.GraphGenerator;
import org.gephi.graph.api.Graph;
import org.gephi.graph.api.GraphModel;
import org.gephi.graph.api.Node;
import org.junit.Assume;
import org.junit.Before;
import org.junit.Test;

/**
 * Runs the layout on Gephi graphs. Skipped when the machine has no OpenCL GPU.
 */
public class ForceAtlasGPUTest {

    @Before
    public void requireGpu() {
        try {
            GpuContext.get();
        } catch (GpuUnavailableException ex) {
            Assume.assumeNoException("No OpenCL GPU on this machine", ex);
        }
    }

    @Test
    public void movesNodesAndKeepsThemFinite() {
        GraphModel graphModel = GraphGenerator.build().generateSmallRandomGraph().addRandomPositions().getGraphModel();
        Graph graph = graphModel.getGraph();
        float[] before = snapshot(graph);

        ForceAtlasGPU layout = new ForceAtlasGPUBuilder().buildLayout();
        layout.setGraphModel(graphModel);
        layout.resetPropertiesValues();
        layout.initAlgo();
        assertTrue(layout.canAlgo());
        for (int i = 0; i < 20 && layout.canAlgo(); i++) {
            layout.goAlgo();
        }
        layout.endAlgo();
        assertFalse(layout.canAlgo());

        float[] after = snapshot(graph);
        boolean moved = false;
        for (int i = 0; i < after.length; i++) {
            assertTrue(Float.isFinite(after[i]));
            moved |= after[i] != before[i];
        }
        assertTrue(moved);
    }

    @Test
    public void keepsFixedNodesAndFollowsStructureChanges() {
        GraphModel graphModel = GraphGenerator.build().generateSmallRandomGraph().addRandomPositions().getGraphModel();
        Graph graph = graphModel.getGraph();
        Node fixedNode = graph.getNodes().toArray()[0];
        fixedNode.setFixed(true);
        float x = fixedNode.x();
        float y = fixedNode.y();

        ForceAtlasGPU layout = new ForceAtlasGPUBuilder().buildLayout();
        layout.setGraphModel(graphModel);
        layout.resetPropertiesValues();
        layout.setApproximateRepulsion(true);
        layout.initAlgo();
        layout.goAlgo();

        Node added = graphModel.factory().newNode("added");
        added.setX(5f);
        added.setY(5f);
        graph.addNode(added);
        graph.addEdge(graphModel.factory().newEdge(added, fixedNode, false));
        layout.goAlgo();
        layout.goAlgo();
        layout.endAlgo();

        assertEquals(x, fixedNode.x(), 0f);
        assertEquals(y, fixedNode.y(), 0f);
        assertTrue(added.x() != 5f || added.y() != 5f);
    }

    @Test
    public void getsEveryProperty() {
        ForceAtlasGPU layout = new ForceAtlasGPUBuilder().buildLayout();
        assertEquals(12, layout.getProperties().length);
    }

    @Test
    public void describesTheGpu() throws Exception {
        String description = new ForceAtlasGPUBuilder().getUI().getDescription();
        assertTrue(description, description.endsWith("Runs on: " + GpuContext.get().deviceName));
    }

    private static float[] snapshot(Graph graph) {
        Node[] nodes = graph.getNodes().toArray();
        float[] positions = new float[2 * nodes.length];
        for (int i = 0; i < nodes.length; i++) {
            positions[2 * i] = nodes[i].x();
            positions[2 * i + 1] = nodes[i].y();
        }
        return positions;
    }
}
