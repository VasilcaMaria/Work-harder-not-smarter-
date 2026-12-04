`timescale 1ns / 1ps
module uart_tx #(
    parameter CLK_FREQ = 40_000_000, 
    parameter BAUD     = 115200
)(
    input  wire       clk,
    input  wire       rst,
    input  wire       tx_start,      
    input  wire [7:0] tx_data,       
    output reg        tx,            
    output wire       tx_busy        
);
    localparam CLKS_PER_BIT = CLK_FREQ / BAUD; 
    localparam S_IDLE  = 2'd0;
    localparam S_START = 2'd1;
    localparam S_DATA  = 2'd2;
    localparam S_STOP  = 2'd3;
    reg [1:0]  state   = S_IDLE;
    reg [15:0] clk_cnt = 16'd0;
    reg [2:0]  bit_idx = 3'd0;
    reg [7:0]  shifter = 8'd0;
    assign tx_busy = (state != S_IDLE);
    always @(posedge clk or posedge rst) begin
        if (rst) begin
            state   <= S_IDLE;
            tx      <= 1'b1; 
            clk_cnt <= 16'd0;
            bit_idx <= 3'd0;
            shifter <= 8'd0;
        end else begin
            case (state)
                S_IDLE: begin
                    tx      <= 1'b1;
                    clk_cnt <= 16'd0;
                    bit_idx <= 3'd0;
                    if (tx_start) begin
                        shifter <= tx_data;
                        state   <= S_START;
                    end
                end
                S_START: begin
                    tx <= 1'b0; 
                    if (clk_cnt == CLKS_PER_BIT - 1) begin
                        clk_cnt <= 16'd0;
                        state   <= S_DATA;
                    end else begin
                        clk_cnt <= clk_cnt + 16'd1;
                    end
                end
                S_DATA: begin
                    tx <= shifter[bit_idx]; 
                    if (clk_cnt == CLKS_PER_BIT - 1) begin
                        clk_cnt <= 16'd0;
                        if (bit_idx == 3'd7) begin
                            bit_idx <= 3'd0;
                            state   <= S_STOP;
                        end else begin
                            bit_idx <= bit_idx + 3'd1;
                        end
                    end else begin
                        clk_cnt <= clk_cnt + 16'd1;
                    end
                end
                S_STOP: begin
                    tx <= 1'b1; 
                    if (clk_cnt == CLKS_PER_BIT - 1) begin
                        clk_cnt <= 16'd0;
                        state   <= S_IDLE;
                    end else begin
                        clk_cnt <= clk_cnt + 16'd1;
                    end
                end
            endcase
        end
    end
endmodule