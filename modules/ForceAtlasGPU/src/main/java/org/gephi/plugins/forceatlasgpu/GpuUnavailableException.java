package org.gephi.plugins.forceatlasgpu;

/**
 * Thrown when no usable OpenCL GPU device is found, or when it can't be initialized.
 */
public class GpuUnavailableException extends Exception {

    private static final long serialVersionUID = 1L;

    public GpuUnavailableException(String message) {
        super(message);
    }

    public GpuUnavailableException(String message, Throwable cause) {
        super(message, cause);
    }
}
