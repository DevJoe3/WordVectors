# This is a rough attempt to code the general structure of
# the word2vec algorithm



# Set parameters
################

vocabulary = ["my","name","is","Bob"] # In practice, this will be imported



# Create abbreviations
V = vocabulary


def main():







# Algorithm
###########


# Pass in the dimension of the embedding space, D
#
# Pass in the size on the vocabulary, V
#
# Pass in the context window size, C
#
# Pass in a 1-hot word, of dimension 1xV, call this the input
# Pass in the index of the input word, a scalar, call this inputIndex
#
# Pass in an array of 1-hot context words, of dimension DxC, call this the output
# Pass in the index of each context word, an array of scalars, dimension 1xC
#
# Pass in the weight matrix, of dimension VxD - the rows/columns of this matrix are the
# vectorial representations of each word, call this w
#
def findError( array input, array output, matrix w, ...etc... ):
	
	# Convert 1-hot input index to an embedded vector
	#
	# Notes: This is quicker than performing mat mul of [input]x[w]
	#
	embeddedInput = w[inputIndex][:]

	
	# Find the distance between the input and all vocabulary words
	# This is the inner product between two words
	# This is achieved by computing [word]x[w]
	#
	# Notes: This can be improved by use of negative sampling
	# This requires setting a criteria and only finding distances between
	# words matching this criteria. For example, those far from our input
	#
	overlaps = w * embeddedInput;


	# Normalise the distances so they are probabilities
	# 
	# Use the exponential normalisation method
	#
	# First, compute the normalisation constant
	#
	normConstant = sum( exp( overlaps[:] ) )

	# Next, find the probabilities of our context words:
	#
	for( each context word ):
		contextProbabilities[i] = overlaps[i]/normConstant



	# Convert the probability set to a scalar we can use as an error value
	# Achieve this by summing all context probabilities
	#
	error = 1 - sum( contextProbabilities[:] )
	
	#END

def updateWeights( similar args to the findError function ):

