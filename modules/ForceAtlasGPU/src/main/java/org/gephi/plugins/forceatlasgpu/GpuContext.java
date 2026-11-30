package org.gephi.plugins.forceatlasgpu;

import static org.jocl.CL.*;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.Locale;
import java.util.logging.Level;
import java.util.logging.Logger;
import org.jocl.CL;
import org.jocl.CLException;
import org.jocl.Pointer;
import org.jocl.Sizeof;
import org.jocl.cl_context;
import org.jocl.cl_context_properties;
import org.jocl.cl_device_id;
import org.jocl.cl_platform_id;
import org.jocl.cl_program;

/**
 * The OpenCL GPU device, context and compiled ForceAtlas2 program, shared by all layout runs of the
 * application.
 * <p>
 * The device is the GPU with the highest score among all OpenCL platforms: discrete GPUs (e.g.
 * NVIDIA) are preferred over integrated ones, then the compute units times clock frequency decide.
 * On Apple Silicon, the only OpenCL GPU is the integrated one. Setting the
 * {@value #DEVICE_PROPERTY} system property to a part of a device name forces that device.
 */
final class GpuContext {

    static final String DEVICE_PROPERTY = "forceatlasgpu.device";
    /** Work-group size of the reduction kernels, must be a power of two. */
    static final int REDUCTION_WORK_GROUP_SIZE = 64;

    private static final Logger LOGGER = Logger.getLogger(GpuContext.class.getName());
    private static final String PROGRAM_RESOURCE = "forceatlas2.cl";

    private static GpuContext shared;
    private static GpuUnavailableException failure;

    final cl_device_id device;
    final cl_context context;
    final cl_program program;
    final String deviceName;

    private GpuContext(cl_device_id device, cl_context context, cl_program program, String deviceName) {
        this.device = device;
        this.context = context;
        this.program = program;
        this.deviceName = deviceName;
    }

    /**
     * Returns the shared context, creating it on first call.
     *
     * @throws GpuUnavailableException if there is no usable GPU, the failure is remembered and
     * thrown again on later calls
     */
    static synchronized GpuContext get() throws GpuUnavailableException {
        if (shared != null) {
            return shared;
        }
        if (failure != null) {
            throw failure;
        }
        try {
            shared = create();
            return shared;
        } catch (GpuUnavailableException ex) {
            failure = ex;
            throw ex;
        } catch (CLException | LinkageError ex) {
            failure = new GpuUnavailableException("OpenCL is not available: " + ex.getMessage(), ex);
            throw failure;
        }
    }

    private static GpuContext create() throws GpuUnavailableException {
        CL.setExceptionsEnabled(true);

        int[] count = new int[1];
        try {
            clGetPlatformIDs(0, null, count);
        } catch (CLException ex) {
            throw new GpuUnavailableException("No OpenCL platform found (" + ex.getMessage()
                    + "). Install the GPU vendor's driver.", ex);
        }
        if (count[0] == 0) {
            throw new GpuUnavailableException("No OpenCL platform found. Install the GPU vendor's driver.");
        }
        cl_platform_id[] platforms = new cl_platform_id[count[0]];
        clGetPlatformIDs(platforms.length, platforms, null);

        String forced = System.getProperty(DEVICE_PROPERTY, "").trim().toLowerCase(Locale.ROOT);
        cl_device_id best = null;
        cl_platform_id bestPlatform = null;
        String bestName = null;
        long bestScore = Long.MIN_VALUE;
        for (cl_platform_id platform : platforms) {
            cl_device_id[] devices = gpuDevices(platform);
            for (cl_device_id device : devices) {
                String name = getString(device, CL_DEVICE_NAME).trim();
                if (!forced.isEmpty() && !name.toLowerCase(Locale.ROOT).contains(forced)) {
                    continue;
                }
                long score = score(device);
                LOGGER.log(Level.FINE, "OpenCL GPU device: {0} (score {1})", new Object[]{name, score});
                if (score > bestScore) {
                    bestScore = score;
                    best = device;
                    bestPlatform = platform;
                    bestName = name;
                }
            }
        }
        if (best == null) {
            throw new GpuUnavailableException(forced.isEmpty()
                    ? "No OpenCL GPU device found."
                    : "No OpenCL GPU device matches " + DEVICE_PROPERTY + "=" + forced + ".");
        }

        cl_context_properties properties = new cl_context_properties();
        properties.addProperty(CL_CONTEXT_PLATFORM, bestPlatform);
        cl_context context = clCreateContext(properties, 1, new cl_device_id[]{best}, null, null, null);
        cl_program program = clCreateProgramWithSource(context, 1, new String[]{loadSource()}, null, null);
        try {
            clBuildProgram(program, 0, null, "-D WG_SIZE=" + REDUCTION_WORK_GROUP_SIZE, null, null);
        } catch (CLException ex) {
            String log = getBuildLog(program, best);
            clReleaseProgram(program);
            clReleaseContext(context);
            throw new GpuUnavailableException("Could not build the OpenCL program on " + bestName + ": "
                    + ex.getMessage() + "\n" + log, ex);
        }
        LOGGER.log(Level.INFO, "ForceAtlas GPU runs on {0} ({1})",
                new Object[]{bestName, getString(best, CL_DEVICE_VERSION).trim()});
        return new GpuContext(best, context, program, bestName);
    }

    private static cl_device_id[] gpuDevices(cl_platform_id platform) {
        int[] count = new int[1];
        try {
            clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 0, null, count);
        } catch (CLException ex) {
            // CL_DEVICE_NOT_FOUND: this platform has no GPU
            return new cl_device_id[0];
        }
        cl_device_id[] devices = new cl_device_id[count[0]];
        clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, devices.length, devices, null);
        return devices;
    }

    private static long score(cl_device_id device) {
        boolean integrated = getInt(device, CL_DEVICE_HOST_UNIFIED_MEMORY) != 0;
        long computeUnits = getInt(device, CL_DEVICE_MAX_COMPUTE_UNITS);
        long clock = getInt(device, CL_DEVICE_MAX_CLOCK_FREQUENCY);
        return (integrated ? 0L : 1L << 40) + computeUnits * Math.max(clock, 1L);
    }

    private static int getInt(cl_device_id device, int parameter) {
        int[] value = new int[1];
        clGetDeviceInfo(device, parameter, Sizeof.cl_int, Pointer.to(value), null);
        return value[0];
    }

    static String getString(cl_device_id device, int parameter) {
        long[] size = new long[1];
        clGetDeviceInfo(device, parameter, 0, null, size);
        byte[] buffer = new byte[(int) size[0]];
        clGetDeviceInfo(device, parameter, buffer.length, Pointer.to(buffer), null);
        return trimNull(buffer);
    }

    private static String getBuildLog(cl_program program, cl_device_id device) {
        try {
            long[] size = new long[1];
            clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, null, size);
            byte[] buffer = new byte[(int) size[0]];
            clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, buffer.length, Pointer.to(buffer), null);
            return trimNull(buffer);
        } catch (CLException ex) {
            return "";
        }
    }

    private static String trimNull(byte[] buffer) {
        int length = buffer.length;
        while (length > 0 && buffer[length - 1] == 0) {
            length--;
        }
        return new String(buffer, 0, length, StandardCharsets.UTF_8);
    }

    private static String loadSource() throws GpuUnavailableException {
        try (InputStream in = GpuContext.class.getResourceAsStream(PROGRAM_RESOURCE)) {
            if (in == null) {
                throw new GpuUnavailableException("Missing OpenCL program resource " + PROGRAM_RESOURCE);
            }
            ByteArrayOutputStream out = new ByteArrayOutputStream();
            in.transferTo(out);
            return out.toString(StandardCharsets.UTF_8);
        } catch (IOException ex) {
            throw new GpuUnavailableException("Could not read the OpenCL program", ex);
        }
    }
}
