import transformer.algorithm as t
import numpy as np
import ipdb as db

def main():
	trans = t.transformer()

	V = np.zeros(shape=(100,10))
	I = np.zeros(shape=(10,5))
	W = np.zeros(shape=(5,1))

	trans.decoder.output.setInput(I)
	trans.decoder.output.init(5,1)
	trans.decoder.output.findUpdateMatrix(V,1)
	trans.decoder.output.findInputGradient(V,1)

	trans.decoder.feedForward.norm.bias.init(10,5)
	trans.decoder.feedForward.norm.bias.setInput(I)
	db.set_trace()



	trans.decoder.feedForward.norm.gain.findMean()
	trans.decoder.feedForward.norm.gain.findVariance()
	

	db.set_trace()



main()
