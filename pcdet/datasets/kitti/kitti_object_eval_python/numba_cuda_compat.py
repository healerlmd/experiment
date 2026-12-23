"""Narrow workaround for an out-of-range CUDA ordinal in a one-GPU process."""


def map_single_visible_context_to_logical_device():
    """Map an out-of-range active CUDA ordinal to device 0 only if handles match.

    Some hosted GPU processes enumerate one device as ordinal 0, while
    ``cuCtxGetDevice`` reports an ordinal outside Numba's local device list.
    Preserve Numba's primary-context identity check before mapping it locally.
    """
    from numba.cuda.cudadrv import devices, driver

    context_type = driver._ActiveContext
    if getattr(context_type, '_openpcdet_single_device_mapping', False):
        return

    original_enter = context_type.__enter__

    def enter_with_visible_ordinal(self):
        active = original_enter(self)
        visible_devices = devices.gpus
        if (active.devnum is None or 0 <= active.devnum < len(visible_devices)
                or len(visible_devices) != 1):
            return active

        primary_context = visible_devices[0].get_primary_context()
        if driver.USE_NV_BINDING:
            active_handle = int(active.context_handle)
            primary_handle = int(primary_context.handle)
        else:
            active_handle = active.context_handle.value
            primary_handle = primary_context.handle.value

        if active_handle == primary_handle:
            active.devnum = 0
            self._tls_cache.ctx_devnum = (active.context_handle, 0)
        return active

    context_type.__enter__ = enter_with_visible_ordinal
    context_type._openpcdet_single_device_mapping = True
