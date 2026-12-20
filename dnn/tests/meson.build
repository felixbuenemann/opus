exe = executable('test_unit_int4', 'test_unit_int4.c',
  include_directories: opus_includes,
  link_with: [dnn_lib, celt_lib, celt_static_libs],
  dependencies: libm,
  install: false)

test('test_unit_int4', exe)
