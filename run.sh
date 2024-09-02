# SET OPERATION PARAMETERS
runW2V=0


# SET W2V PARAMETERS
steps=250
stepSize=0.01
wordDimension=5
contextSpread=2
sampleSize=100

# SET TRANSFORMER PARAMETERS
stepsT=1000
stepSizeT=0.001
maximumSentenceLengthT=15
sampleNumberT=142
FFDimensionT=11
sampleSizeT=10



##############################################

ROOT=$(pwd)

if [ $runW2V = '1' ]; then
	# RUN WORD2VEC
	cd word2vec
	python3 main.py << DOC
YES
$steps
$stepSize
$wordDimension
$contextSpread
$sampleSize
DOC

	# MOVE RESULTS TO TRANSFORMER
	cd ..
	cp word2vec/output/wordVectors.tsv transformer/input/wordVectors.tsv
	cd transformer/input

	# ADD SPECIAL TOKENS
	echo -n "<PAD>" > wordVectors.tmp
	for (( i=0; i<$wordDimension; i++ )); do
		if [ $i = '0' ]; then
			echo -n "	1" >> wordVectors.tmp
		else
			echo -n "	0" >> wordVectors.tmp
		fi
	done
	echo "	" >> wordVectors.tmp

	echo -n "<START>" >> wordVectors.tmp
	for (( i=0; i<$wordDimension; i++ )); do
		if [ $i = '1' ]; then
			echo -n "	1" >> wordVectors.tmp
		else
			echo -n "	0" >> wordVectors.tmp
		fi
	done
	echo "	" >> wordVectors.tmp

	echo -n "<END>" >> wordVectors.tmp
	for (( i=0; i<$wordDimension; i++ )); do
		if [ $i = '2' ]; then
			echo -n "	1" >> wordVectors.tmp
		else
			echo -n "	0" >> wordVectors.tmp
		fi
	done
	echo "	" >> wordVectors.tmp

	echo -n "." >> wordVectors.tmp
	for (( i=0; i<$wordDimension; i++ )); do
		if [ $i = '3' ]; then
			echo -n "	1" >> wordVectors.tmp
		else
			echo -n "	0" >> wordVectors.tmp
		fi
	done
	echo "	" >> wordVectors.tmp


	# COMBINE FILES
	cat wordVectors.tsv >> wordVectors.tmp
	mv wordVectors.tmp vocabMatrix.tsv
fi

# RUN TRANSFORMER
cd $ROOT
cd transformer
python3 main.py << DOC
YES
$sampleSizeT
$stepsT
$stepSizeT
$maximumSentenceLengthT
$sampleNumberT
$FFDimensionT
$wordDimension
DOC
