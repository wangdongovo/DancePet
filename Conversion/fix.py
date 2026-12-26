import onnx
m=onnx.load('models/maggie.onnx')
for n in m.graph.node:
 if n.name=='/refine_OS8/Where':
  vals=[onnx.numpy_helper.to_array(next(i for i in m.graph.node if i.output[0]==j).attribute[0].t) for j in n.input[1:]]
  print(vals)
  n.op_type="Or";del n.input[1]
onnx.save(m,'models/maggie.onnx')
