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
        float[][] digits = ReadDigits();
        
        // Input layer
        Node[] inputNodes = new Node[64];
        for (int i = 0; i < 64; i++)
        {
            inputNodes[i] = new Node();
            inputNodes[i].Value = digits[0][i];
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
            segmentNodes[i].Value = segmentNodes[i].CalculateValue();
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
        
        
    }

    static float[][] ReadDigits()
    {
        var digits = new float[10][];
        for (int digit = 0; digit <= 9; digit++)
        {
            string[] files = Directory.GetFiles(Path.Combine(DigitsDir, digit.ToString()), "*.pgm");
            digits[digit] = new float[files.Length * 64];
            for (int i = 0; i < files.Length; i++)
            {
                float[] pixels = ReadImage(files[i]);
                Array.Copy(pixels, 0, digits[digit], i * 64, 64);
            }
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
}