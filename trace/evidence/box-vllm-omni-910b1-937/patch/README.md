# Patch

The candidate is a deliberate visible perturbation of the registered DiT
target: `x0 = xt + sigma_t * v` becomes `x0 = xt + sigma_t * v * 1.15`.

See [visible-source.diff](visible-source.diff). The no-op control installs the
same source unchanged, so it must reproduce the cold-parent output bit for bit.
