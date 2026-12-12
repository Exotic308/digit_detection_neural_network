namespace digit_detection_neural_network;

class Program
{
    const string DigitsDir = "/Users/neven.ignjic/Desktop/digit_detection_neural_network/digit_detection_neural_network/digits";

    class Node
    {
        public float Value;
    }

    class NotFirstNode : Node
    {
        public float[] Weights;
        public float Bias;
        public Node[] PreviousNodes;
        public float TrainedWeightDiff;
        
        public float CalculateValue()
        {
            float sum = 0;
            for (int i = 0; i < PreviousNodes.Length; i++)
                sum += PreviousNodes[i].Value * Weights[i];
            sum += Bias;
            return Sigmoid(sum);
        }
        
        public float Sigmoid(float x)
        {
            return 1 / (1 + (float)Math.Exp(-x));
        }
        
        // For how much to move the question it is mr. Vaso!
        public void ApplyTraining(float learningRate)
        {
            // Correct each weight
            // More "oppionated" weights are affected more
            for (int i = 0; i < Weights.Length; i++)
            {
                Weights[i] += TrainedWeightDiff 
                              * PreviousNodes[i].Value 
                              * learningRate;
            }

            // Correct bias, my guess is this is not correct but works good enough
            Bias += TrainedWeightDiff * learningRate; 
        }
    }
    
    static float[] GenerateRandomWeights(int count)
    {
        Random random = new Random();
        float[] weights = new float[count];
        for (int i = 0; i < count; i++)
            weights[i] = (float)(random.NextDouble() * 2 - 1);
        return weights;
    }
    
    static void Main(string[] args)
    {
        float[][][] db = ReadDigits();
        
        // Input layer
        Node[] inputNodes = new Node[64];
        for (int i = 0; i < 64; i++)
        {
            inputNodes[i] = new Node();
        }
        
        // 7-segment
        NotFirstNode[] segmentNodes = new NotFirstNode[7];
        for (int i = 0; i < 7; ++i)
        {
            segmentNodes[i] = new NotFirstNode()
            {
                Weights = GenerateRandomWeights(64),
                Bias = 0,
                PreviousNodes = inputNodes
            };
        }

        NotFirstNode[] outputNodes = new NotFirstNode[10];
        for(int i = 0; i < 10; ++i)
        {
            outputNodes[i] = new NotFirstNode()
            {
                Weights = GenerateRandomWeights(7),
                Bias = 0,
                PreviousNodes = segmentNodes
            };
        }

        // Network is set up

        // Method for evaluating network with a given bitmap
        void Evaluate(float[] bitmap)
        {
            for (int i = 0; i < inputNodes.Length; i++)
                inputNodes[i].Value = bitmap[i];

            foreach (var node in segmentNodes)
                node.Value = node.CalculateValue();

            foreach (var node in outputNodes)
                node.Value = node.CalculateValue();
        }


        void Train(int digit, int sample)
        {
            float[] bitmap = db[digit][sample];
            Evaluate(bitmap);

            // We have now current output

            for (int i = 0; i < outputNodes.Length; i++)
            {
                var node = outputNodes[i];

                // Expected is 1 on correct digit, 0 on all others - maybe not best but eg. 8 and 9 share most segments...
                float expected = i == digit ? 1f : 0f;

                node.TrainedWeightDiff = (expected - node.Value) * node.Value * (1 - node.Value); // IZVOD
            }


            for (int i = 0; i < segmentNodes.Length; i++)
            {
                var node = segmentNodes[i];

                float error = 0;

                foreach (var outputNode in outputNodes)
                    error += outputNode.TrainedWeightDiff * outputNode.Weights[i];

                node.TrainedWeightDiff = error * node.Value * (1 - node.Value);
            }

            foreach (var node in outputNodes)
                node.ApplyTraining(0.3f);

            foreach (var node in segmentNodes)
                node.ApplyTraining(0.3f);
        }
        
        // This can also be improved, we possibly use same data multiple times and some skip - shuffle would be more appropriate
        for (int epoch = 0; epoch < 300; ++epoch)
        {
            int[] sampleProgress = new int[10];
            for (int i = 0; i <= 9; ++i)
                sampleProgress[i] = 0;
            
            bool moreSamples = true;
            while (moreSamples)
            {
                moreSamples = false;
                for(int digit = 0; digit <= 9; ++digit)
                {
                    if(sampleProgress[digit] < db[digit].Length)
                    {
                        Train(digit, sampleProgress[digit]);
                        sampleProgress[digit]++;
                        moreSamples = true;
                    }
                }
            }

            for(int trainRandom = 0; trainRandom < 10 * db[0].Length; ++trainRandom)
            {
                int digit = new Random().Next(0, 10);
                int sample = new Random().Next(0, db[digit].Length);
                Train(digit, sample);
            }
        }

        Console.WriteLine("Training complete");

        // One test to show all outputs
        float[] testBitmap = db[9][100]; // digit 9, some random sample 100
        Evaluate(testBitmap);
        PrintOutputNodes();
        void PrintOutputNodes()
        {
            for (int i = 0; i < outputNodes.Length; i++)
            {
                var node = outputNodes[i];
                Console.WriteLine($"Digit {i}: {node.Value}");
            }
        }
        
        Console.WriteLine("Nodes exported to:");
        Console.WriteLine(Path.GetFullPath("x.pgm"));
        for (int i = 0; i < segmentNodes.Length; i++)
        {
            SaveImage(segmentNodes[i].Weights, 8, 8, $"segment{i}.pgm");
        }
        
        for (int i = 0; i < outputNodes.Length; i++)
        {
            var outputNode = outputNodes[i];
            float[] values = new float[64];

            for (int s = 0; s < segmentNodes.Length; s++)
            {
                var segmentNode = segmentNodes[s];

                for (int p = 0; p < values.Length; p++)
                {
                    values[p] += segmentNode.Weights[p]
                                 * outputNode.Weights[s];
                }
            }

            SaveImage(values, 8, 8, $"output{i}.pgm");
        }

        int correct = 0;
        int tests = 10000;
        // Tester
        for (int testIndex = 0; testIndex < tests; ++testIndex)
        {
            int testDigit = new Random().Next(0, 10);
            int testSample = new Random().Next(0, db[testDigit].Length);
            testBitmap = db[testDigit][testSample];
            Evaluate(testBitmap);

            float max = -1;
            int maxIndex = -1;
            for(int outputs = 0; outputs < outputNodes.Length; ++outputs)
            {
                if(outputNodes[outputs].Value > max)
                {
                    max = outputNodes[outputs].Value;
                    maxIndex = outputs;
                }
            }
            if(maxIndex == testDigit)
                correct++;
        }        
        Console.WriteLine($"Ran {tests} tests. Correct: {correct}/{tests}");
    }

    static float[][][] ReadDigits()
    {
        // 10 digits, x samples, 64 pixels - 64 can't be added
        var digits = new float[10][][];

        for (int digit = 0; digit <= 9; digit++)
        {
            string[] files = Directory.GetFiles(Path.Combine(DigitsDir, digit.ToString()), "*.pgm");
            digits[digit] = new float[files.Length][];
            for (int i = 0; i < files.Length; i++)
                digits[digit][i] = ReadImage(files[i]);
        }

        return digits;
    }

    static float[] ReadImage(string path)
    {
        byte[] bytes = File.ReadAllBytes(path);
        var pixels = new float[64];
        for (int i = 0; i < 64; i++)
            pixels[i] = bytes[11 + i] / 255f;
        return pixels;
    }
    
    static void SaveImage(float[] values, int width, int height, string path)
    {
        float min = values.Min();
        float max = values.Max();
        float range = max - min;

        using var writer = new BinaryWriter(File.Create(path));

        writer.Write(System.Text.Encoding.ASCII.GetBytes($"P5\n{width} {height}\n255\n"));

        foreach (float value in values)
            writer.Write((byte)Math.Round((value - min) / range * 255));
    }
}