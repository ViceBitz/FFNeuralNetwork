import java.util.*;
import java.io.*;
import java.text.DecimalFormat;

/**
* N-layer feed-forward fully-connected neural network, consisting of an input layer, N hidden layers, and an output layer.
* Trains on truth tables utilizing gradient descent with backpropagation to update weights for each training iteration.
* 
* @author Victor Gong
* @version 4/26/2024
*
*
* Table of Contents
* -----------------
* setConfig
* formatConfigStructure
* echoConfig
* allocateTrainingArrays
* allocateMajorArrays
* readNextFullLine
* saveWeightsToFile
* validateWeightsConfig
* readWeightsFromFile
* readConfigFromFile
* readInputFromFile
* readOutputFromFile
* putTestCase
* setWeightsManually
* getRandomDouble
* setWeightsRandomly
* populateArrays
* calculate_hidden1BigTheta
* calculate_hidden2BigTheta
* calculate_outputBigTheta
* calculateError
* runNetworkWithTestcase
* runNetwork
* runNetworkForTraining
* trainNetwork
* reportResults
* main
*/

public class Main
{
/*
* -- Configuration --
*/
   public static int[] numNodes;

   public static int numActivationLayers;
   public static int numConnectivityLayers;

   public static double learningFactor;

   public static int weightPopulationMode; //0 = Manual | 1 = Random | 2 = File Read
   public static double minRand;
   public static double maxRand;

   public static double minErrorThreshold;
   public static int maxCycles; //Maximum training cycles
   public static int keepAlive; //Cycles per keep alive prompt

   public static ActivationFunction activationFunction;

   public static int inputSize;
   public static boolean isTraining;
   public static boolean printWeights;
   public static boolean saveWeights;

   public static String weightsFileName;
   public static String controlFileName;
   public static String inputFolderName;
   public static String truthFileName;

   public static int fileLetterStart;

   public static final String DEFAULT_CONTROL_FILENAME = "TrainControl.txt";
   public static long networkStartTime;

   
/*
* Constants/Calculated
*/
   public static int INPUT_LAYER = 0;
   public static int FIRST_HIDDEN_LAYER = 1;
   public static int OUTPUT_LAYER;
   

/*
* -- Nodes (activations) --
*/
   public static double[][] a;

/*
* -- Weights --
*/
   public static double[][][] w;

/*
* -- Variables (hidden layers: j) --
*/

/*
* theta = dot product of all activations in previous layer and all weights leading to this node
*/
   public static double[][] theta;

/*
* -- Variables (output layer: i) --
*/

/*
* psi = omega * f'(theta), where f is activation function
*/
   public static double[][] psi;

/*
* -- Input/Output Structures --
*/
   public static double[][] inputSet;
   public static String[] inputFileName;
   public static double[][] truthSet;

/*
* -- Training Variables --
*/
   public static int cycle;
   public static double averageError;

/* 
* [[------CONFIGURATION SETUP------]]
*/

/**
* Initializes all of the constants under the "Configuration" section
*/
   public static void setConfig()
   {
      networkStartTime = System.currentTimeMillis();
      readConfigFromFile();

      numConnectivityLayers = numActivationLayers - 1;
      OUTPUT_LAYER = numActivationLayers - 1;

   } //public static void setConfig()

/* 
* [[------CONFIGURATION ECHO------]]
*/

/**
* Helper method to print network configuration as A-B-C
*/
   public static String formatConfigStructure(int[] numNodes, int numActivationLayers)
   {
      String configString = "";

      int alpha;
      for (alpha = 0; alpha < numActivationLayers; alpha++)
      {
         configString += (alpha == 0 ? "" : "-") + numNodes[alpha];
      }

      return configString;
   } //public static String formatConfigStructure(int[] numNodes, int numActivationLayers)

/**
* Prints the current configuration info of the network, which includes all of
* the constants defined in the "Configuration" section
*/
   public static void echoConfig() throws IllegalArgumentException
   {
      System.out.println(formatConfigStructure(numNodes, numActivationLayers) + " NETWORK CONFIGURATION");
      System.out.println("------------------------------------------------------");

      System.out.println("Process: " + (isTraining ? "Training" : "Running") + "\n");

      System.out.println("Control File: " + controlFileName);
      System.out.println("Input File: " + inputFolderName);
      System.out.println("File Starting Letter: " + fileLetterStart);

      if (saveWeights)
      {
         System.out.println("Weight File: " + weightsFileName);
      }
      System.out.println();
      
      if (isTraining) //Training only parameters
      {
         System.out.println("Learning Factor: " + learningFactor);

         System.out.println("Random Minimum: " + minRand);
         System.out.println("Random Maximum: " + maxRand + "\n");

         System.out.println("Minimum Error Threshold: " + minErrorThreshold);
         System.out.println("Max Iteration Cycles: " + maxCycles + "\n");
         System.out.println("Training Set Size: " + inputSize);

         System.out.println("Truth File: " + truthFileName);
      } //if (isTraining)

      System.out.println();

      System.out.println("Weight Population Mode: " + (weightPopulationMode == 0 ? "Manual" : weightPopulationMode == 1 ? "Random" : "File"));
      System.out.println("Print Weights: " + (printWeights ? "Yes" : "No"));
      System.out.println("Save Weights: " + (saveWeights ? "Yes" : "No"));

      if (weightPopulationMode == 2) //Validate the weight file config with current config
      {
         validateWeightsConfig();
      }
      
      System.out.println("------------------------------------------------------");

   } //public static void echoConfig()

/*
* [[------ALLOCATE MEMORY------]]
*/

/**
* Allocates memory for all of the training data sets
*/
   public static void allocateTrainingArrays()
   {
      int alpha;

      psi = new double[numActivationLayers][0]; //Create psi jagged array

      for (alpha = FIRST_HIDDEN_LAYER; alpha < numActivationLayers; alpha++)
      {
         psi[alpha] = new double[numNodes[alpha]];
      }


      theta = new double[numConnectivityLayers][0]; //Create theta jagged array

      for (alpha = FIRST_HIDDEN_LAYER; alpha < numActivationLayers - 1; alpha++)
      {
         theta[alpha] = new double[numNodes[alpha]];
      }
   } //public static void allocateTrainingArrays()

/**
* Allocate memory for the node and weights, with sizes of previously defined constants (network parameters)
*/
   public static void allocateMajorArrays()
   {
      int alpha;

      a = new double[numActivationLayers][0]; //Create activations jagged array

      for (alpha = 0; alpha < numActivationLayers; alpha++)
      {
         a[alpha] = new double[numNodes[alpha]];
      }

      inputSet = new double[inputSize][numNodes[INPUT_LAYER]];
      inputFileName = new String[inputSize];
      truthSet = new double[inputSize][numNodes[OUTPUT_LAYER]];

      w = new double[numConnectivityLayers][0][0]; //Create weights jagged array

      for (alpha = 0; alpha < numConnectivityLayers; alpha++)
      {
         w[alpha] = new double[numNodes[alpha]][numNodes[alpha+1]];
      }

      if (isTraining) allocateTrainingArrays(); //If training mode, then allocate training-specific structures
      
   } //public static void allocateMajorArrays()

/**
* [[------FILE I/O METHODS------]]
*/

/*
* Reads lines until a non-empty line is encountered (basically skips empty lines)
*/
   public static String readNextFullLine(BufferedReader fileIn) throws IOException
   {
      String nextLine = "";
      while (fileIn.ready() && nextLine.equals(""))
      {
         nextLine = fileIn.readLine();
      }

      return nextLine;
   }

/*
* Saves the current weights into the file with name designated by weightFileName
*/
   public static void saveWeightsToFile()
   {
      try
      {
         FileOutputStream fileOut = new FileOutputStream(weightsFileName);
         DataOutputStream dataOut = new DataOutputStream(fileOut);

         int alpha, beta, gamma;
         
         dataOut.writeInt(numActivationLayers);
         for (alpha = 0; alpha < numActivationLayers; alpha++)
         {
            dataOut.writeBytes(" ");
            dataOut.writeInt(numNodes[alpha]);
         }

         for (alpha = 0; alpha < numConnectivityLayers; alpha++) //Save weights
         {
            for (beta = 0; beta < numNodes[alpha]; beta++)
            {
               for (gamma = 0; gamma < numNodes[alpha+1]; gamma++)
               {
                  dataOut.writeDouble(w[alpha][beta][gamma]);
               }
            }
         } //for (alpha = 0; alpha < numConnectivityLayers; alpha++)

         dataOut.close();
      } //try
      catch (IOException e)
      {
         System.out.println("Error in writing weights file.");
         e.printStackTrace();
      }

   } //public static void saveWeightsToFile()

/*
* Validates the weight configuration by comparing the weight file header to the current network
* configuration
*/

   public static void validateWeightsConfig()
   {
      try
      {
         FileInputStream fileIn = new FileInputStream(weightsFileName);
         DataInputStream dataIn = new DataInputStream(fileIn);

         int alpha;
         int readNumActivationLayers;
         int[] readNumNodes;

         readNumActivationLayers = dataIn.readInt();
         readNumNodes = new int[readNumActivationLayers];

         for (alpha = 0; alpha < readNumActivationLayers; alpha++)
         {
            dataIn.readByte();
            readNumNodes[alpha] = dataIn.readInt();
         }

         if (!(readNumActivationLayers == numActivationLayers)) //Number of layers don't match
         {
            dataIn.close();
            throw new IllegalArgumentException("Wrong configuration in weights file! " +
               "Current: " + formatConfigStructure(numNodes, numActivationLayers) +
               " | Weights: " + formatConfigStructure(readNumNodes, readNumActivationLayers));
         }

         for (alpha = 0; alpha < numActivationLayers; alpha++)
         {
            if (!(numNodes[alpha] == readNumNodes[alpha])) //Number of activations in specific layer don't match
            {
               dataIn.close();
               throw new IllegalArgumentException("Wrong configuration in weights file! " +
                  "Current: " + formatConfigStructure(numNodes, numActivationLayers) +
                  " | Weights: " + formatConfigStructure(readNumNodes, readNumActivationLayers));
            }
         } //for (n = 0; n < numActivationLayers; n++)

         dataIn.close();
      } //try
      catch (IOException e)
      {
         System.out.println("Error in reading weights file.");
         e.printStackTrace();
      }
   } //public static void validateWeightsConfig()

/*
* Reads the weights from file with name designated by weightFileName to
* the inputToHiddenWeights and hiddenToOutputWeights arrays
*/
   public static void readWeightsFromFile()
   {
      try
      {
         FileInputStream fileIn = new FileInputStream(weightsFileName);
         DataInputStream dataIn = new DataInputStream(fileIn);

         int alpha, beta, gamma;

         dataIn.readInt();                                       //Read in configuration
         for (alpha = 0; alpha < numActivationLayers; alpha++)
         {
            dataIn.readByte();
            dataIn.readInt();
         }

         for (alpha = 0; alpha < numConnectivityLayers; alpha++) //Read weights
         {
            for (beta = 0; beta < numNodes[alpha]; beta++)
            {
               for (gamma = 0; gamma < numNodes[alpha+1]; gamma++)
               {
                  w[alpha][beta][gamma] = dataIn.readDouble();
               }
            }
         } //for (alpha = 0; alpha < numConnectivityLayers; alpha++)
      } //try
      catch (IOException e)
      {
         System.out.println("Error in reading weights file.");
         e.printStackTrace();
      }
   } //public static void readWeightsFromFile()

/*
* Reads the network configuration from file with name designated by controlFileName and stores
* in respective config variables
*/
   public static void readConfigFromFile()
   {
      try
      {
         BufferedReader fileIn = new BufferedReader(new FileReader(controlFileName));
         StringTokenizer s;

         s = new StringTokenizer(readNextFullLine(fileIn));
         s.nextToken();
         numActivationLayers = Integer.parseInt(s.nextToken());

         s = new StringTokenizer(readNextFullLine(fileIn));
         s.nextToken();
         numNodes = new int[numActivationLayers];
         
         int alpha;
         for (alpha = 0; alpha < numActivationLayers; alpha++)
         {
            numNodes[alpha] = Integer.parseInt(s.nextToken());
         }

         s = new StringTokenizer(readNextFullLine(fileIn));
         s.nextToken();
         learningFactor = Double.parseDouble(s.nextToken());

         s = new StringTokenizer(readNextFullLine(fileIn));
         s.nextToken();
         weightPopulationMode = Integer.parseInt(s.nextToken());

         s = new StringTokenizer(readNextFullLine(fileIn));
         s.nextToken();
         minRand = Double.parseDouble(s.nextToken());

         s = new StringTokenizer(readNextFullLine(fileIn));
         s.nextToken();
         maxRand = Double.parseDouble(s.nextToken());

         s = new StringTokenizer(readNextFullLine(fileIn));
         s.nextToken();
         minErrorThreshold = Double.parseDouble(s.nextToken());

         s = new StringTokenizer(readNextFullLine(fileIn));
         s.nextToken();
         maxCycles = Integer.parseInt(s.nextToken());

         s = new StringTokenizer(readNextFullLine(fileIn));
         s.nextToken();
         keepAlive = Integer.parseInt(s.nextToken());

         s = new StringTokenizer(readNextFullLine(fileIn));
         s.nextToken();
         String actFunctName = s.nextToken();
         if (actFunctName.toLowerCase().equals("sigmoid"))
         {
            activationFunction = new Sigmoid();
         }

         s = new StringTokenizer(readNextFullLine(fileIn));
         s.nextToken();
         inputSize = Integer.parseInt(s.nextToken());

         s = new StringTokenizer(readNextFullLine(fileIn));
         s.nextToken();
         isTraining = s.nextToken().toLowerCase().equals("true");

         s = new StringTokenizer(readNextFullLine(fileIn));
         s.nextToken();
         printWeights = s.nextToken().toLowerCase().equals("true");

         s = new StringTokenizer(readNextFullLine(fileIn));
         s.nextToken();
         saveWeights = s.nextToken().toLowerCase().equals("true");

         s = new StringTokenizer(readNextFullLine(fileIn));
         s.nextToken();
         weightsFileName = s.nextToken();
         
         s = new StringTokenizer(readNextFullLine(fileIn));
         s.nextToken();
         inputFolderName = s.nextToken();

         s = new StringTokenizer(readNextFullLine(fileIn));
         s.nextToken();
         truthFileName = s.nextToken();

         s = new StringTokenizer(readNextFullLine(fileIn));
         s.nextToken();
         fileLetterStart = s.nextToken().charAt(0);
      } //try
      catch (IOException e)
      {
         System.out.println("Error in reading control file.");
         e.printStackTrace();
      }
   } //public static void readConfigFromFile()

/*
* Reads the network testcases from file with name designated by inputFileName and stores
* in the trainingSet and truth table
*/
   public static void readInputFromFile()
   {
      try
      {
         int testcase, in;

         for (testcase = 0; testcase < inputSize; testcase++)
         {
            String fileLetter = Character.toString((char)(fileLetterStart + testcase/5));
            String fileName = inputFolderName + "/" + inputFolderName + "_" + (testcase%5+1) + "_" + fileLetter + ".bin";
            FileInputStream fileIn = new FileInputStream(fileName);
            DataInputStream dataIn = new DataInputStream(fileIn);

            inputFileName[testcase] = fileName;
            for (in = 0; in < numNodes[INPUT_LAYER]; in++) //Read inputs
            {
               inputSet[testcase][in] = dataIn.readDouble();
            }
         } //for (testcase = 0; testcase < trainingSize; testcase++)
      } //try
      catch (IOException e)
      {
         System.out.println("Error in reading input file.");
         e.printStackTrace();
      }
   } //public static void readInputFromFile()

/**
 * Reads the network truth set (expected output for training) from file with name designated by
 * outputFileName and stores in truthSet
 */
   public static void readOutputFromFile()
   {
      try
      {
         BufferedReader fileIn = new BufferedReader(new FileReader(truthFileName));
         StringTokenizer s;

         int testcase, out;

         for (testcase = 0; testcase < inputSize; testcase++)
         {
            s = new StringTokenizer(readNextFullLine(fileIn));

            for (out = 0; out < numNodes[OUTPUT_LAYER]; out++) //Read truth outputs
            {
               truthSet[testcase][out] = Double.parseDouble(s.nextToken());
            }
         } //for (testcase = 0; testcase < trainingSize; testcase++)
      } //try
      catch (IOException e)
      {
         System.out.println("Error in reading output file.");
         e.printStackTrace();
      }
   } //public static void readInputFromFile()

/*
* [[------POPULATE MEMORY------]]
*/

/**
* Sets the data in the input nodes based on the training set test cases (for training)
*/
   public static void putTestCase(int testCase)
   {
      int alpha, beta;

      alpha = INPUT_LAYER;
      for (beta = 0; beta < numNodes[INPUT_LAYER]; beta++)
      {
         a[alpha][beta] = inputSet[testCase][beta];
      }
   }
/**
* Manually sets the weights of the network
*/
   public static void setWeightsManually()
   {
   /*
   * In the order of W000 W010 W001 W011.... W100 W200 W300 W400... (per current node per node in previous layer)
   */
      double[] quickInsertWeights = {-10.32817201684592, -10.3282159594406, -9.316541184180373}; 

      int alpha, beta, gamma;
      int index = 0;

      for (alpha = 0; alpha < numConnectivityLayers; alpha++) //Read weights
      {
         for (beta = 0; beta < numNodes[alpha]; beta++)
         {
            for (gamma = 0; gamma < numNodes[alpha+1]; gamma++)
            {
               w[alpha][beta][gamma] = quickInsertWeights[index++];
            }
         }
      } //for (alpha = 0; alpha < numConnectivityLayers; alpha++)
   } //public static void setWeightsManually()

/*
* Returns a random double value between minRand and maxRand inclusive
*/
   public static double getRandomDouble()
   {
      return minRand + (Math.random() * ((maxRand - minRand)));
   }

/**
* Set the weights of the network randomly in the range [minRand, maxRand]
*/
   public static void setWeightsRandomly()
   {
      int alpha, beta, gamma;

      for (alpha = 0; alpha < numConnectivityLayers; alpha++) //Read weights
      {
         for (beta = 0; beta < numNodes[alpha]; beta++)
         {
            for (gamma = 0; gamma < numNodes[alpha+1]; gamma++)
            {
               w[alpha][beta][gamma] = getRandomDouble();
            }
         }
      } //for (alpha = 0; alpha < numConnectivityLayers; alpha++)
   } //public static void setWeightsRandomly()

/**
* Populates (1) all of the weight arrays (manually/randomly) (2) training and truth set
*/
   public static void populateArrays()
   {
      if (weightPopulationMode == 0) //Populate weight arrays
      {
         setWeightsManually();
      }
      else if (weightPopulationMode == 1)
      {
         setWeightsRandomly();
      }
      else if (weightPopulationMode == 2)
      {
         readWeightsFromFile();
      }

      readInputFromFile();     //Populate training or running data

      if (isTraining)
      {
         readOutputFromFile(); //Populate truth table if training
      }

   } //public static void populateArrays()

/*
* [[------SUPPORTING METHODS------]]
*/

/* 
* Calculates big theta for any layer (dot product of previous activations and weights)
*/
   public static double calculate_BigTheta(int n, int gamma)
   {
      int beta;

      double bigTheta = 0.0;
      for (beta = 0; beta < numNodes[n-1]; beta++)
      {
         bigTheta += a[n-1][beta] * w[n-1][beta][gamma];
      }

      return bigTheta;
   } //public static double calculate_BigTheta(int alpha, int gamma)

/*
* Calculates the error given smallOmega_i, with the formula 1/2 * (smallOmega_i)^2
*/
   public static double calculateError(double smallOmega_i)
   {
      return 0.5 * smallOmega_i * smallOmega_i;
   }
   
/*
* [[------RUN NETWORK------]]
*/


/*
* Runs the network for specific testcase, with result in F[i]'s. Calculates each activation with the dot product
* between the vector of activations of the previous layer and the vector representing their respective weights. These
* dot products are wrapped with the activation function and propagated to F[i]'s.
*/
   public static void runNetworkWithTestcase(int testcase)
   {
      int alpha, gamma;
      double bigTheta;

      for (alpha = FIRST_HIDDEN_LAYER; alpha < numActivationLayers; alpha++)
      {
         for (gamma = 0; gamma < numNodes[alpha]; gamma++)
         {
            bigTheta = calculate_BigTheta(alpha, gamma);
            a[alpha][gamma] = activationFunction.f(bigTheta);
         }
         
      }
   } //public static void runNetworkWithTestcase()

/*
* Runs the network with all testcases, with result in F[i]'s. Saves the results to a truth table
* for reporting results, not to calculate error. This allows the network to run multiple testcases at once.
*/
   public static void runNetwork()
   {
      int alpha, beta, testcase;
      
      for (testcase = 0; testcase < inputSize; testcase++)
      {
         putTestCase(testcase);
         runNetworkWithTestcase(testcase);

         alpha = OUTPUT_LAYER;
         for (beta = 0; beta < numNodes[OUTPUT_LAYER]; beta++) //Save results to truth table for reporting later
         {
            truthSet[testcase][beta] = a[alpha][beta];
         }
         
      } //for (testcase = 0; testcase < inputSize; testcase++)
   } //public static void runNetwork()

/*
* Runs the network specifically for training, same functionality as the normal runNetwork method,
* except with two additions at the end: calculating smallOmega_i = T_i - F_i and using that smallOmega_i
* to calculate small psi_i = w_i * f'(bigTheta_i)
*/
   public static void runNetworkForTraining(int testCase)
   {
      int alpha, beta, gamma;
      
      for (alpha = FIRST_HIDDEN_LAYER; alpha < numActivationLayers - 1; alpha++)
      {
         for (gamma = 0; gamma < numNodes[alpha]; gamma++)
         {
            theta[alpha][gamma] = calculate_BigTheta(alpha, gamma);
            a[alpha][gamma] = activationFunction.f(theta[alpha][gamma]);
         }
      }

      double outputBigTheta = 0.0;  //bigTheta_i = dot product of values of activations in previous layer and their weights 
      double smallOmega_i = 0.0;    //smallOmega_i = T_i - F_i

      alpha = OUTPUT_LAYER;
      for (beta = 0; beta < numNodes[alpha]; beta++)
      {
         outputBigTheta = calculate_BigTheta(alpha, beta);
         a[alpha][beta] = activationFunction.f(outputBigTheta);

         smallOmega_i = truthSet[testCase][beta] - a[alpha][beta]; 
         psi[alpha][beta] = smallOmega_i * activationFunction.fPrime(outputBigTheta); 
      }
   } //public static void runNetworkForTraining()

/*
* [[------TRAIN NETWORK------]]
*/

   public static void trainNetwork()
   {
/* Primary training loop, cycles over training set until conditions reached:
* (1) Maximum cycles reached
* (2) Calculated average error under the target threshold (cycle != 0)
*/
      cycle = 0;
      averageError = 0.0;

      int alpha, beta, gamma;
      int testCase;

      double bigOmega = 0.0;
      double smallOmega_i = 0.0;

      while (cycle < maxCycles && (cycle == 0 || averageError > minErrorThreshold))
      {
         averageError = 0.0;

         for (testCase = 0; testCase < inputSize; testCase++)
         {
            putTestCase(testCase);
            runNetworkForTraining(testCase);

            for (alpha = OUTPUT_LAYER-1; alpha >= FIRST_HIDDEN_LAYER; alpha--)
            {
               for (beta = 0; beta < numNodes[alpha]; beta++) //Layer alpha --> alpha+1 weight updates up to 1st hidden
               {
                  bigOmega = 0.0;
                  for (gamma = 0; gamma < numNodes[alpha+1]; gamma++)
                  {
                     bigOmega += psi[alpha+1][gamma] * w[alpha][beta][gamma];
                     w[alpha][beta][gamma] += learningFactor * a[alpha][beta] * psi[alpha+1][gamma];
                  }
                  psi[alpha][beta] = bigOmega * activationFunction.fPrime(theta[alpha][beta]);
               }
            } //for (alpha = OUTPUT_LAYER-1; alpha > FIRST_HIDDEN_LAYER; alpha++)

            alpha = INPUT_LAYER;
            for (beta = 0; beta < numNodes[alpha]; beta++) //Input layer --> first hidden layer weight updates
            {
               for (gamma = 0; gamma < numNodes[alpha+1]; gamma++)
               {
                  w[alpha][beta][gamma] += learningFactor * a[alpha][beta] * psi[alpha+1][gamma];
               }
            } //for (beta = 0; beta < numNodes[alpha]; beta++)

            runNetworkWithTestcase(testCase);                //Run network with new weights

            alpha = OUTPUT_LAYER;
            for (beta = 0; beta < numNodes[alpha]; beta++)   //Add the errors of this testcase to the total error
            {
               smallOmega_i = truthSet[testCase][beta] - a[alpha][beta];
               averageError += calculateError(smallOmega_i);
            }

         } //for (int testCase = 0; testCase < trainingSize; testCase++)

         averageError /= (double) inputSize;  //Divide total error by trainingSize to yield average error
         cycle++;

         if (keepAlive != 0 && cycle % keepAlive == 0)
         {
            System.out.printf("Iteration %d, Error = %f\n", cycle, averageError);
         }
      } //while (cycle < maxCycles && (cycle == 0 || averageError > minErrorThreshold))
   } //public static void trainNetwork()

/*
* [[------REPORT RESULT------]]
*/
   public static void reportResults()
   {
      if (isTraining) //Report training results (print the weights, error, cycles)
      {
         int num;
         int testCase, alpha, beta, gamma;

         System.out.println("Training Results");
         System.out.println("------------------------------------------------------");

         if (printWeights)                    //Report weights
         {
            System.out.println("Weights:"); //Weights in format: (a,h1,h2,F)(#) --> (h1,h2,F)(#)

            for (alpha = 0; alpha < numConnectivityLayers; alpha++)
            {
               for (beta = 0; beta < numNodes[alpha]; beta++)
               {
                  for (gamma = 0; gamma < numNodes[alpha+1]; gamma++)
                  {
                     System.out.println("l" + (alpha) + " --> l" + (alpha+1) + " | " + w[alpha][beta][gamma]);
                  }
               }
            } //for (alpha = 0; alpha < numConnectivityLayers; alpha++)

            System.out.println();
         } //if (printWeights)

         System.out.print("Reason(s): "); //Report other training results (reason, error, cycles, truth table)

         if (cycle >= maxCycles)
         {
            System.out.println("Maximum cycles reached (" + maxCycles + ")");
         }
         if (averageError <= minErrorThreshold)
         {
            System.out.println("Error threshold reached (" + minErrorThreshold + ")");
         }
         System.out.println();

         System.out.println("Average Error: "     + averageError + "\n");  //Report error

         System.out.println("Cycles: "    + cycle + "\n");                 //Report cycles

         System.out.println("Outputs: ");                                //Report outputs

         for (num = 0; num < 5; num++)
         {
            for (testCase = num; testCase < inputSize; testCase+=5)
            {
               putTestCase(testCase);
               runNetworkForTraining(testCase);

               
               System.out.print("In: "); //Print the test case and output of this test case
               System.out.print(inputFileName[testCase] + " ");
               

               System.out.print("| Out: ");

               alpha = OUTPUT_LAYER;
               for (beta = 0; beta < numNodes[alpha]; beta++)
               {
                  System.out.print(String.format("%.2f",a[OUTPUT_LAYER][beta]) + " ");
               }
               System.out.println();
               /*
               System.out.print("| Truth: "); //Print expected output (truth table)
               for (beta = 0; beta < numNodes[alpha]; beta++)
               {
                  System.out.print(truthSet[testCase][beta] + " ");
               }
               System.out.println();
               */
               
            } //for (testCase = 0; testCase < trainingSize; testCase++)
         }

         System.out.println("------------------------------------------------------");
      } //if (isTraining)

      else //Report running results
      {
         int num;
         int testCase, alpha, beta;
         
         for (num = 0; num < 5; num++)
         {
            for (testCase = num; testCase < inputSize; testCase+=5)
            {
               
               System.out.print("Input: "); //Print the test case and output of this test case

               System.out.print(inputFileName[testCase] + " ");

               System.out.print("| Out: ");
               
               alpha = OUTPUT_LAYER;
               for (beta = 0; beta < numNodes[alpha]; beta++)
               {
                  System.out.print(String.format("%.2f",truthSet[testCase][beta]) + " ");
               }
               System.out.println();
            } //for (testCase = 0; testCase < trainingSize; testCase++)
         } //for (num = 0; num < 5; num++)
         System.out.println("------------------------------------------------------");
      } //if (isTraining) else

      System.out.println("Time Taken: " + (System.currentTimeMillis() - networkStartTime) + " ms");
      System.out.println("------------------------------------------------------");
   } //public static void reportResults()

/*
* Driver method
*/
   public static void main(String args[])
   {
      controlFileName = args.length == 0 ? DEFAULT_CONTROL_FILENAME : args[0];    //Initialize control file name

      setConfig();                  //Set the network configurations (parameters)

      try
      {
         echoConfig();              //Echo the configurations
         allocateMajorArrays();     //Allocate major arrays
         populateArrays();          //Populate those arrays

         if (isTraining)            //Train or run network depending on configuration
         {
            trainNetwork();
         }
         else
         {
            runNetwork();
         }
         reportResults();           //Report results

         if (saveWeights)           //Save weights to file (if configuration enabled)
         {
            saveWeightsToFile();
         }
      }
      catch (IllegalArgumentException e)
      {
         e.printStackTrace();
      }
   } //public static void main(String args[])
} //public class Main