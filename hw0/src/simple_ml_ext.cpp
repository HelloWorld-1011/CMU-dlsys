#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cmath>
#include <iostream>
#include<vector>
#include<algorithm>

namespace py = pybind11;


void softmax_regression_epoch_cpp(const float *X, const unsigned char *y,
								  float *theta, size_t m, size_t n, size_t k,
								  float lr, size_t batch)
{
    /**
     * A C++ version of the softmax regression epoch code.  This should run a
     * single epoch over the data defined by X and y (and sizes m,n,k), and
     * modify theta in place.  Your function will probably want to allocate
     * (and then delete) some helper arrays to store the logits and gradients.
     *
     * Args:
     *     X (const float *): pointer to X data, of size m*n, stored in row
     *          major (C) format
     *     y (const unsigned char *): pointer to y data, of size m
     *     theta (float *): pointer to theta data, of size n*k, stored in row
     *          major (C) format
     *     m (size_t): number of examples
     *     n (size_t): input dimension
     *     k (size_t): number of classes
     *     lr (float): learning rate / SGD step size
     *     batch (int): SGD minibatch size
     *
     * Returns:
     *     (None)
     */

    /// BEGIN YOUR CODE
    int num_examples = m;
    int input_dimension = n;
    int num_classes = k;

    // 遍历
    for(int i=0;i<num_examples;i+=batch){
        int act_batch = std::min((int)batch,num_examples-i);
        std::vector<float>X_b(act_batch*input_dimension);
        std::vector<int>y_b(act_batch);
        // 切片
        for(int j=0; j<act_batch; j++){
            for(int r=0;r<input_dimension;r++){
                X_b[j*input_dimension+r] = X[(i+j)*input_dimension+r];
            }
        }
        for(int j=0;j<act_batch;j++){
            y_b[j] = y[i+j];
        }

        // 算概率矩阵
        std::vector<float> aim(act_batch*num_classes,0);
        for(int j=0;j<act_batch;j++){
            for(int r=0;r<input_dimension;r++){
                float tmp = X_b[j*input_dimension+r];
                for(int s=0;s<num_classes;s++){
                    aim[j*num_classes+s]+=tmp*theta[r*num_classes+s];
                }
            }
        }

        for(int j=0;j<aim.size();j++){
            aim[j]=std::exp(aim[j]);
        }

        for(int j=0;j<act_batch;j++){
            float sm=0.0;
            for(int r=0;r<num_classes;r++){
                sm+=aim[j*num_classes+r];
            }
            for(int r=0;r<num_classes;r++){
                aim[j*num_classes+r]/=sm;
            }
        }

        // 算梯度
        for(int j=0;j<act_batch;j++){
            aim[j*num_classes+y_b[j]]-=1;
        }

        std::vector<float>grad_theta(input_dimension*num_classes);

        for(int j=0;j<act_batch;j++){
            for(int r=0;r<input_dimension;r++){
                float tmp=X_b[j*input_dimension+r];
                for(int s=0;s<num_classes;s++){
                    grad_theta[r*num_classes+s]+=tmp*aim[j*num_classes+s];
                }
            }
        }

        for(int j=0;j<grad_theta.size();j++)grad_theta[j]/=act_batch;

        // 梯度下降
        for(int j=0;j<grad_theta.size();j++){
            theta[j] -= lr * grad_theta[j];
        }
    }
    /// END YOUR CODE
}


/**
 * This is the pybind11 code that wraps the function above.  It's only role is
 * wrap the function above in a Python module, and you do not need to make any
 * edits to the code
 */
PYBIND11_MODULE(simple_ml_ext, m) {
    m.def("softmax_regression_epoch_cpp",
    	[](py::array_t<float, py::array::c_style> X,
           py::array_t<unsigned char, py::array::c_style> y,
           py::array_t<float, py::array::c_style> theta,
           float lr,
           int batch) {
        softmax_regression_epoch_cpp(
        	static_cast<const float*>(X.request().ptr),
            static_cast<const unsigned char*>(y.request().ptr),
            static_cast<float*>(theta.request().ptr),
            X.request().shape[0],
            X.request().shape[1],
            theta.request().shape[1],
            lr,
            batch
           );
    },
    py::arg("X"), py::arg("y"), py::arg("theta"),
    py::arg("lr"), py::arg("batch"));
}
