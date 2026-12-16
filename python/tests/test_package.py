def test_import():
    import delta_kernel

    assert delta_kernel.__name__ == "delta_kernel"
    assert issubclass(delta_kernel.KernelError, Exception)
