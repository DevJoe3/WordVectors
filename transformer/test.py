import transformer.algorithm as t
import numpy as np
import ipdb as db

a = t.transformer()


V = np.zeros(shape=(5,10))
I = np.zeros(shape=(5,5))
W = np.zeros(shape=(1,5))
db.set_trace()

a.decoder.output.setInput(I)
a.decoder.output.init(1,5)
a.decoder.output.findUpdateMatrix(V,1)
