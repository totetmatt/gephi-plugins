package org.gephi.plugins.forceatlasgpu;

import static org.jocl.CL.*;

import org.jocl.Pointer;
import org.jocl.Sizeof;
import org.jocl.cl_command_queue;
import org.jocl.cl_kernel;
import org.jocl.cl_mem;

/**
 * ForceAtlas2 state and iterations on the GPU, independent from Gephi's graph API.
 * <p>
 * The graph is given as arrays indexed by node: masses, adjacency lists (each edge being listed
 * once in each of its two nodes' lists) and positions. Iterations run entirely on the GPU, only
 * positions are copied to and from the host, and only when asked to.
 * <p>
 * Not thread-safe: one instance is used by one thread at a time.
 */
final class GpuForceAtlas2 implements AutoCloseable {

    private static final int PARTIALS_COUNT = 64;

    private final GpuContext gpu;
    private final cl_command_queue queue;
    private final cl_kernel boundsPartialKernel;
    private final cl_kernel boundsFinalKernel;
    private final cl_kernel clearGridKernel;
    private final cl_kernel splatKernel;
    private final cl_kernel reduceLevelKernel;
    private final cl_kernel forceAtlas2Kernel;
    private final long nodesWorkGroupSize;

    private int nodesCount;
    private float outboundAttCompensation;
    private final cl_mem[] positions = new cl_mem[2];
    private int current;
    private cl_mem movements;
    private cl_mem masses;
    private cl_mem fixedFlags;
    private cl_mem adjacency;
    private cl_mem neighbors;
    private cl_mem weights;
    private cl_mem partials;
    private cl_mem bounds;
    private cl_mem grid;
    private int gridDepth;
    private boolean closed;

    GpuForceAtlas2(GpuContext gpu) {
        this.gpu = gpu;
        this.queue = clCreateCommandQueue(gpu.context, gpu.device, 0, null);
        this.boundsPartialKernel = clCreateKernel(gpu.program, "boundsPartial", null);
        this.boundsFinalKernel = clCreateKernel(gpu.program, "boundsFinal", null);
        this.clearGridKernel = clCreateKernel(gpu.program, "clearGrid", null);
        this.splatKernel = clCreateKernel(gpu.program, "splat", null);
        this.reduceLevelKernel = clCreateKernel(gpu.program, "reduceLevel", null);
        this.forceAtlas2Kernel = clCreateKernel(gpu.program, "forceAtlas2", null);
        long size = 64;
        for (cl_kernel kernel : new cl_kernel[]{clearGridKernel, splatKernel, reduceLevelKernel, forceAtlas2Kernel}) {
            size = Math.min(size, maxWorkGroupSize(kernel));
        }
        this.nodesWorkGroupSize = Long.highestOneBit(Math.max(size, 1));
    }

    String getDeviceName() {
        return gpu.deviceName;
    }

    int getNodesCount() {
        return nodesCount;
    }

    /**
     * Uploads the graph structure and resets the speed and inertia of every node.
     *
     * @param masses mass of each node
     * @param adjacency for each node, the offset and count of its entries in {@code neighbors}
     * (2 ints per node)
     * @param neighbors indices of the neighbors, each edge being listed once per extremity
     * @param weights weight of each entry of {@code neighbors}
     * @param positions x and y of each node (2 floats per node)
     */
    void setGraph(float[] masses, int[] adjacency, int[] neighbors, float[] weights, float[] positions) {
        int count = masses.length;
        if (adjacency.length != 2 * count || positions.length != 2 * count || neighbors.length != weights.length) {
            throw new IllegalArgumentException("Inconsistent graph arrays");
        }
        releaseGraph();
        nodesCount = count;
        if (count == 0) {
            return;
        }
        double massSum = 0;
        for (float mass : masses) {
            massSum += mass;
        }
        outboundAttCompensation = (float) (massSum / count);

        this.masses = createBuffer(masses);
        this.adjacency = createBuffer(adjacency);
        this.neighbors = createBuffer(neighbors.length == 0 ? new int[1] : neighbors);
        this.weights = createBuffer(weights.length == 0 ? new float[1] : weights);
        this.fixedFlags = createBuffer(new int[count]);
        float[] initialMovements = new float[4 * count];
        for (int i = 0; i < count; i++) {
            initialMovements[4 * i + 2] = 1f;
        }
        this.movements = createBuffer(initialMovements);
        this.positions[0] = createBuffer(positions);
        this.positions[1] = clCreateBuffer(gpu.context, CL_MEM_READ_WRITE, (long) Sizeof.cl_float * 2 * count, null, null);
        current = 0;
        this.partials = clCreateBuffer(gpu.context, CL_MEM_READ_WRITE, (long) Sizeof.cl_float4 * PARTIALS_COUNT, null, null);
        this.bounds = clCreateBuffer(gpu.context, CL_MEM_READ_WRITE, Sizeof.cl_float4, null, null);
    }

    /** Overwrites the positions, e.g. after the user moved nodes. */
    void writePositions(float[] xy) {
        if (nodesCount == 0) {
            return;
        }
        clEnqueueWriteBuffer(queue, positions[current], CL_TRUE, 0, (long) Sizeof.cl_float * 2 * nodesCount,
                Pointer.to(xy), 0, null, null);
    }

    /** Sets which nodes don't move (non-zero) and which do (zero). */
    void writeFixed(int[] fixed) {
        if (nodesCount == 0) {
            return;
        }
        clEnqueueWriteBuffer(queue, fixedFlags, CL_TRUE, 0, (long) Sizeof.cl_int * nodesCount,
                Pointer.to(fixed), 0, null, null);
    }

    /** Reads the current positions into {@code xy} (2 floats per node). */
    void readPositions(float[] xy) {
        if (nodesCount == 0) {
            return;
        }
        clEnqueueReadBuffer(queue, positions[current], CL_TRUE, 0, (long) Sizeof.cl_float * 2 * nodesCount,
                Pointer.to(xy), 0, null, null);
    }

    /** Enqueues {@code iterations} iterations and waits for them to complete. */
    void iterate(int iterations, ForceAtlas2Settings settings) {
        if (nodesCount == 0 || iterations <= 0) {
            return;
        }
        boolean approximate = settings.approximateRepulsion;
        int depth = settings.resolveDepth(nodesCount);
        int ring = settings.resolveRing();
        if (approximate) {
            ensureGrid(depth);
        }
        for (int iteration = 0; iteration < iterations; iteration++) {
            cl_mem in = positions[current];
            cl_mem out = positions[1 - current];
            if (approximate) {
                buildQuadTree(in, depth);
            }
            int a = 0;
            setArg(forceAtlas2Kernel, a++, in);
            setArg(forceAtlas2Kernel, a++, out);
            setArg(forceAtlas2Kernel, a++, movements);
            setArg(forceAtlas2Kernel, a++, masses);
            setArg(forceAtlas2Kernel, a++, fixedFlags);
            setArg(forceAtlas2Kernel, a++, adjacency);
            setArg(forceAtlas2Kernel, a++, neighbors);
            setArg(forceAtlas2Kernel, a++, weights);
            setArg(forceAtlas2Kernel, a++, bounds);
            // The kernel doesn't read the grid in exact mode, any buffer fits the argument
            setArg(forceAtlas2Kernel, a++, approximate ? grid : bounds);
            setArg(forceAtlas2Kernel, a++, nodesCount);
            setArg(forceAtlas2Kernel, a++, approximate ? 1 : 0);
            setArg(forceAtlas2Kernel, a++, depth);
            setArg(forceAtlas2Kernel, a++, ring);
            setArg(forceAtlas2Kernel, a++, (float) settings.scalingRatio);
            setArg(forceAtlas2Kernel, a++, (float) settings.gravity);
            setArg(forceAtlas2Kernel, a++, settings.strongGravityMode ? 1 : 0);
            setArg(forceAtlas2Kernel, a++, settings.linLogMode ? 1 : 0);
            setArg(forceAtlas2Kernel, a++, settings.outboundAttractionDistribution ? 1 : 0);
            setArg(forceAtlas2Kernel, a++, outboundAttCompensation);
            setArg(forceAtlas2Kernel, a++, (float) settings.edgeWeightInfluence);
            setArg(forceAtlas2Kernel, a++, (float) Math.max(settings.slowDown, 1e-6));
            setArg(forceAtlas2Kernel, a++, (float) settings.maxForce);
            enqueue(forceAtlas2Kernel, nodesCount);
            current = 1 - current;
        }
        clFinish(queue);
    }

    private void buildQuadTree(cl_mem in, int depth) {
        setArg(boundsPartialKernel, 0, in);
        setArg(boundsPartialKernel, 1, nodesCount);
        setArg(boundsPartialKernel, 2, partials);
        long[] global = {(long) GpuContext.REDUCTION_WORK_GROUP_SIZE * PARTIALS_COUNT};
        long[] local = {GpuContext.REDUCTION_WORK_GROUP_SIZE};
        clEnqueueNDRangeKernel(queue, boundsPartialKernel, 1, null, global, local, 0, null, null);

        setArg(boundsFinalKernel, 0, partials);
        setArg(boundsFinalKernel, 1, PARTIALS_COUNT);
        setArg(boundsFinalKernel, 2, bounds);
        clEnqueueNDRangeKernel(queue, boundsFinalKernel, 1, null, local, local, 0, null, null);

        int cells = levelOffset(depth);
        setArg(clearGridKernel, 0, grid);
        setArg(clearGridKernel, 1, cells);
        enqueue(clearGridKernel, cells);

        setArg(splatKernel, 0, in);
        setArg(splatKernel, 1, masses);
        setArg(splatKernel, 2, nodesCount);
        setArg(splatKernel, 3, bounds);
        setArg(splatKernel, 4, depth);
        setArg(splatKernel, 5, grid);
        enqueue(splatKernel, nodesCount);

        setArg(reduceLevelKernel, 0, grid);
        for (int level = depth - 2; level >= 0; level--) {
            int size = 1 << (level + 1);
            setArg(reduceLevelKernel, 1, level);
            enqueue(reduceLevelKernel, size * size);
        }
    }

    /** Number of cells before level {@code level}, i.e. the total cells count of a tree of that depth. */
    static int levelOffset(int level) {
        return ((1 << (2 * (level + 1))) - 4) / 3;
    }

    private void ensureGrid(int depth) {
        if (grid != null && gridDepth == depth) {
            return;
        }
        if (grid != null) {
            clReleaseMemObject(grid);
        }
        grid = clCreateBuffer(gpu.context, CL_MEM_READ_WRITE, (long) Sizeof.cl_float4 * levelOffset(depth), null, null);
        gridDepth = depth;
    }

    private void enqueue(cl_kernel kernel, int items) {
        long local = nodesWorkGroupSize;
        long global = ((items + local - 1) / local) * local;
        clEnqueueNDRangeKernel(queue, kernel, 1, null, new long[]{global}, new long[]{local}, 0, null, null);
    }

    private long maxWorkGroupSize(cl_kernel kernel) {
        long[] value = new long[1];
        clGetKernelWorkGroupInfo(kernel, gpu.device, CL_KERNEL_WORK_GROUP_SIZE, Sizeof.size_t, Pointer.to(value), null);
        return value[0];
    }

    private cl_mem createBuffer(float[] data) {
        return clCreateBuffer(gpu.context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                (long) Sizeof.cl_float * data.length, Pointer.to(data), null);
    }

    private cl_mem createBuffer(int[] data) {
        return clCreateBuffer(gpu.context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                (long) Sizeof.cl_int * data.length, Pointer.to(data), null);
    }

    private static void setArg(cl_kernel kernel, int index, cl_mem value) {
        clSetKernelArg(kernel, index, Sizeof.cl_mem, Pointer.to(value));
    }

    private static void setArg(cl_kernel kernel, int index, int value) {
        clSetKernelArg(kernel, index, Sizeof.cl_int, Pointer.to(new int[]{value}));
    }

    private static void setArg(cl_kernel kernel, int index, float value) {
        clSetKernelArg(kernel, index, Sizeof.cl_float, Pointer.to(new float[]{value}));
    }

    private void releaseGraph() {
        for (int i = 0; i < positions.length; i++) {
            positions[i] = release(positions[i]);
        }
        movements = release(movements);
        masses = release(masses);
        fixedFlags = release(fixedFlags);
        adjacency = release(adjacency);
        neighbors = release(neighbors);
        weights = release(weights);
        partials = release(partials);
        bounds = release(bounds);
        grid = release(grid);
        gridDepth = 0;
        nodesCount = 0;
    }

    private static cl_mem release(cl_mem mem) {
        if (mem != null) {
            clReleaseMemObject(mem);
        }
        return null;
    }

    @Override
    public void close() {
        if (closed) {
            return;
        }
        closed = true;
        releaseGraph();
        clReleaseKernel(boundsPartialKernel);
        clReleaseKernel(boundsFinalKernel);
        clReleaseKernel(clearGridKernel);
        clReleaseKernel(splatKernel);
        clReleaseKernel(reduceLevelKernel);
        clReleaseKernel(forceAtlas2Kernel);
        clReleaseCommandQueue(queue);
    }
}
