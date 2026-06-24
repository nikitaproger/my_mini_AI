#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <time.h>
#define INPUT_SIZE    4
#define HIDDEN1_SIZE  12    
#define HIDDEN2_SIZE  8      
#define OUTPUT_SIZE   1
#define EPOCH         100000
#define LR            0.7
double w_ih[INPUT_SIZE][HIDDEN1_SIZE];
double w_h1h2[HIDDEN1_SIZE][HIDDEN2_SIZE];
double w_ho[HIDDEN2_SIZE][OUTPUT_SIZE];
double activate(double x) {
    return 1.0 / (1.0 + exp(-x));
}
double activate_deriv(double x) {
    double a = activate(x);
    return a * (1 - a);
}
double forward(const double inputs[INPUT_SIZE]) {
    double hidden1[HIDDEN1_SIZE];
    double hidden2[HIDDEN2_SIZE];
    double pre_hidden1[HIDDEN1_SIZE];
    double pre_hidden2[HIDDEN2_SIZE];

    for(int h = 0; h < HIDDEN1_SIZE; h++) {
        double sum = 0;
        for(int i = 0; i < INPUT_SIZE; i++) {
            sum += inputs[i] * w_ih[i][h];
        }
        pre_hidden1[h] = sum;
        hidden1[h] = activate(sum);
    }
    for(int h = 0; h < HIDDEN2_SIZE; h++) {
        double sum = 0;
        for(int i = 0; i < HIDDEN1_SIZE; i++) {
            sum += hidden1[i] * w_h1h2[i][h];
        }
        pre_hidden2[h] = sum;
        hidden2[h] = activate(sum);
    }
    double output_sum = 0;
    for(int h = 0; h < HIDDEN2_SIZE; h++) {
        output_sum += hidden2[h] * w_ho[h][0];
    }
    return activate(output_sum);
}
void train(const double data[][INPUT_SIZE], const double expected[], int samples) {
    double hidden1[HIDDEN1_SIZE], pre_hidden1[HIDDEN1_SIZE];
    double hidden2[HIDDEN2_SIZE], pre_hidden2[HIDDEN2_SIZE];
    double output, pre_output;
    for(int epoch = 0; epoch < EPOCH; epoch++) {
        double total_loss = 0;
        for(int s = 0; s < samples; s++) {
            for(int h = 0; h < HIDDEN1_SIZE; h++) {
                double sum = 0;
                for(int i = 0; i < INPUT_SIZE; i++) {
                    sum += data[s][i] * w_ih[i][h];
                }
                pre_hidden1[h] = sum;
                hidden1[h] = activate(sum);
            }
            for(int h = 0; h < HIDDEN2_SIZE; h++) {
                double sum = 0;
                for(int i = 0; i < HIDDEN1_SIZE; i++) {
                    sum += hidden1[i] * w_h1h2[i][h];
                }
                pre_hidden2[h] = sum;
                hidden2[h] = activate(sum);
            }
            pre_output = 0;
            for(int h = 0; h < HIDDEN2_SIZE; h++) {
                pre_output += hidden2[h] * w_ho[h][0];
            }
            output = activate(pre_output);
            double error = expected[s] - output;
            total_loss += error * error;
            double delta_output = error * activate_deriv(pre_output);
            for(int h = 0; h < HIDDEN2_SIZE; h++) {
                w_ho[h][0] += LR * delta_output * hidden2[h];
            }
            double delta_hidden2[HIDDEN2_SIZE];
            for(int h = 0; h < HIDDEN2_SIZE; h++) {
                delta_hidden2[h] = delta_output * w_ho[h][0] * activate_deriv(pre_hidden2[h]);
            }
            for(int i = 0; i < HIDDEN1_SIZE; i++) {
                for(int h = 0; h < HIDDEN2_SIZE; h++) {
                    w_h1h2[i][h] += LR * delta_hidden2[h] * hidden1[i];
                }
            }
            double delta_hidden1[HIDDEN1_SIZE];
            for(int h = 0; h < HIDDEN1_SIZE; h++) {
                double error_sum = 0;
                for(int j = 0; j < HIDDEN2_SIZE; j++) {
                    error_sum += delta_hidden2[j] * w_h1h2[h][j];
                }
                delta_hidden1[h] = error_sum * activate_deriv(pre_hidden1[h]);
            }
            for(int i = 0; i < INPUT_SIZE; i++) {
                for(int h = 0; h < HIDDEN1_SIZE; h++) {
                    w_ih[i][h] += LR * delta_hidden1[h] * data[s][i];
                }
            }
        }
        if(epoch % 10000 == 0) {
            printf("����� %d, ������: %.6f\n", epoch, total_loss / samples);
        }
    }
}

int main(void) {
    double training_data[16][INPUT_SIZE] = {
        {0, 0, 0, 0},   
        {0, 0, 0, 1},   
        {0, 0, 1, 0},   
        {0, 0, 1, 1},  
        {0, 1, 0, 0},   
        {0, 1, 0, 1},
        {0, 1, 1, 0},   
        {0, 1, 1, 1},   
        {1, 0, 0, 0},   
        {1, 0, 0, 1},  
        {1, 0, 1, 0},   
        {1, 0, 1, 1},   
        {1, 1, 0, 0},   
        {1, 1, 0, 1},   
        {1, 1, 1, 0},   
        {1, 1, 1, 1}  
    };
    const double expected_output[16] = {
        1,  // 0 0 0 0
        0,  // 0 0 0 1
        0,  // 0 0 1 0
        1,  // 0 0 1 1
        0,  // 0 1 0 0
        1,  // 0 1 0 1
        1,  // 0 1 1 0
        0,  // 0 1 1 1
        0,  // 1 0 0 0
        1,  // 1 0 0 1
        1,  // 1 0 1 0
        0,  // 1 0 1 1
        1,  // 1 1 0 0
        0,  // 1 1 0 1
        0,  // 1 1 1 0
        1   // 1 1 1 1
    };
    srand(time(NULL));

    for(int i = 0; i < INPUT_SIZE; i++)
        for(int h = 0; h < HIDDEN1_SIZE; h++)
            w_ih[i][h] = ((double)rand() / RAND_MAX) * 2 - 1;
    for(int i = 0; i < HIDDEN1_SIZE; i++)
        for(int h = 0; h < HIDDEN2_SIZE; h++)
            w_h1h2[i][h] = ((double)rand() / RAND_MAX) * 2 - 1;
    
    for(int h = 0; h < HIDDEN2_SIZE; h++)
        w_ho[h][0] = ((double)rand() / RAND_MAX) * 2 - 1;
    printf("�������� �������� ר������ (4 �����, 16 ��������)...\n");
    printf("-----------------------------------------------------------\n");
    train(training_data, expected_output, 16);
    printf("-----------------------------------------------------------\n");
    printf("�������� ���������!\n\n");
    printf("���������� ����� ��������:\n");
    printf("-----------------------------------\n");
    int correct = 0;
    for(int i = 0; i < 16; i++) {
        double pred = forward(training_data[i]);
        int ok = ((pred >= 0.5 && expected_output[i] == 1) ||
                  (pred < 0.5 && expected_output[i] == 0));
        if(ok) correct++;
        int ones = (int)training_data[i][0] + (int)training_data[i][1] + 
                   (int)training_data[i][2] + (int)training_data[i][3];
        
        printf("%d %d %d %d (��.%d) -> %.3f (����.%d) %s\n",
               (int)training_data[i][0],
               (int)training_data[i][1],
               (int)training_data[i][2],
               (int)training_data[i][3],
               ones,
               pred, 
               (int)expected_output[i], 
               ok ? "?" : "?");
    }
    printf("-----------------------------------\n");
    printf("��������: %d/16 (%.1f%%)\n\n", correct, correct * 100.0 / 16.0);
    printf("�������� �� ����� ������:\n");
    double test[6][4] = {
        {0, 0, 0, 0},
        {0, 1, 1, 0},
        {1, 0, 1, 1},
        {1, 1, 0, 0},
        {1, 1, 1, 1},
        {1, 0, 0, 1}
    };
    for(int i = 0; i < 6; i++) {
        double pred = forward(test[i]);
        int ones = (int)test[i][0] + (int)test[i][1] + 
                   (int)test[i][2] + (int)test[i][3];
        printf("%.0f %.0f %.0f %.0f (��.%d) -> %.3f %s\n",
               test[i][0], test[i][1], test[i][2], test[i][3], ones, pred,
               (pred >= 0.5) ? "(������)" : "(��������)");
    }
    
    return 0;
}
