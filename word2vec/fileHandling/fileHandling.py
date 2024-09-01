import re
import ipdb as db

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
