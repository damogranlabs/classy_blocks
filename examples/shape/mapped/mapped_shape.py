import classy_blocks as cb

mesh = cb.Mesh()


shape = cb.MappedShape.from_file("port9.shape")
shape.optimize()

mesh.add(shape)

# cb.FixedCountGrader(mesh).grade()
cb.SimpleGrader(mesh, 0.05).grade()
mesh.write("../../case/system/blockMeshDict", debug_path="debug.vtk")
