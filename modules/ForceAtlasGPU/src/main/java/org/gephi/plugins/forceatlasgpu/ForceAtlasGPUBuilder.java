package org.gephi.plugins.forceatlasgpu;

import javax.swing.Icon;
import javax.swing.JPanel;
import org.gephi.layout.spi.Layout;
import org.gephi.layout.spi.LayoutBuilder;
import org.gephi.layout.spi.LayoutUI;
import org.openide.util.NbBundle;
import org.openide.util.lookup.ServiceProvider;

/**
 * Registers the {@link ForceAtlasGPU} layout.
 */
@ServiceProvider(service = LayoutBuilder.class)
public class ForceAtlasGPUBuilder implements LayoutBuilder {

    private final LayoutUI ui = new ForceAtlasGPUUI();

    @Override
    public String getName() {
        return NbBundle.getMessage(ForceAtlasGPUBuilder.class, "ForceAtlasGPU.name");
    }

    @Override
    public LayoutUI getUI() {
        return ui;
    }

    @Override
    public ForceAtlasGPU buildLayout() {
        return new ForceAtlasGPU(this);
    }

    private static class ForceAtlasGPUUI implements LayoutUI {

        /**
         * Returns the description followed by the GPU the layout runs on, or why there is none.
         * Opens the OpenCL context on first call, which can take a moment.
         */
        @Override
        public String getDescription() {
            String device;
            try {
                device = NbBundle.getMessage(ForceAtlasGPUBuilder.class, "ForceAtlasGPU.device",
                        GpuContext.get().deviceName);
            } catch (GpuUnavailableException ex) {
                device = NbBundle.getMessage(ForceAtlasGPUBuilder.class, "ForceAtlasGPU.device.unavailable",
                        ex.getMessage());
            }
            return NbBundle.getMessage(ForceAtlasGPUBuilder.class, "ForceAtlasGPU.description") + "\n\n" + device;
        }

        @Override
        public Icon getIcon() {
            return null;
        }

        @Override
        public JPanel getSimplePanel(Layout layout) {
            return null;
        }

        @Override
        public int getQualityRank() {
            return 4;
        }

        @Override
        public int getSpeedRank() {
            return 5;
        }
    }
}
