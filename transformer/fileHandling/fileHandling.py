import re
import ipdb as db
import numpy as np

# Return an array of words
def loadCorpus( inputFile, wordAmount ):
	file = open(inputFile)

	# Initialise array for storage
	corpus = []
	vocabulary = ["a"]

	# Set offset for column headings
	offset = 3

	# Set the column containing the data
	columnNumber = 2

	# Loop over all words
	for i in range(0, wordAmount + offset, 1):

		# Grab the current line
		line = file.readlines(1)

		# Do nothing until offset reached
		if( i >= offset):

			# Split the current line on tabs (\t)
			lineColumns = re.split(r'\t+',line[0])

			# Ensure the desired column exists
			if( len(lineColumns) >= columnNumber ):

				# Pick the required column
				corpus.append(lineColumns[columnNumber])

				# If the word is new, add it to our vocabulary
				for j in range( 0, len(vocabulary), 1):

					if( vocabulary[j] == lineColumns[columnNumber] ):
						break

					if( j == len(vocabulary) - 1 ):
						vocabulary.append(lineColumns[columnNumber])

	file.close()
	return [corpus,vocabulary]

# Loop over corspus
# Split corpus on full stops
# Return an array of sentences
# Each word in each sentence is separated by 'delimiter'
def corpusToSentences( corpus, delimiter ):

	sentences = [""]
	sentenceNumber = 0

	# Loop over corpus
	for i in range(0, len(corpus), 1):

		if( corpus[i] != '.' ):
			sentences[sentenceNumber] = sentences[sentenceNumber] + corpus[i] + delimiter
		else:
			sentenceNumber = sentenceNumber + 1
			sentences.append('')

	return sentences





# Return an array of words
def loadVocabularyMatrix( inputFile, wordAmount, dimension ):
	file = open(inputFile)

	# Set abbreviations
	d = dimension
	n = wordAmount

	# Initialise array for storage
	vocabMatrix = np.zeros(shape=(n,d))
	vocabulary = []

	# Set offset for column headings
	colOffset = 0

	# Set offset for row headings
	rowOffset = 1

	# Loop over all words
	for i in range(0, n, 1):

		# Grab the current line
		line = file.readlines(1)

		# Do nothing until offset reached
		if( i >= colOffset):

			# Split the current line on tabs (\t)
			lineColumns = re.split(r'\t+',line[0])

			# Store the current word
			vocabulary.append( lineColumns[0] )

			# Loop over each dimension of the current word
			for j in range(0,d,1):

				# Append to the vocabMatrix
				vocabMatrix[i,j] = lineColumns[j+rowOffset]



	file.close()
	return [vocabMatrix, vocabulary]
