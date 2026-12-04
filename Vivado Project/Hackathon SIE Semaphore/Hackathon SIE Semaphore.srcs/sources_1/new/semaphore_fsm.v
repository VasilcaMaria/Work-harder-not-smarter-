`timescale 1ns / 1ps
module semaphore_fsm(
    input  wire       clk,    
    input  wire       rst,    
    output reg  [1:0] state   
);
    localparam STATE_RED    = 2'd0;
    localparam STATE_YELLOW = 2'd1;
    localparam STATE_GREEN  = 2'd2;
    
    localparam ONE_SEC_MAX  = 26'd39_999_999;
    reg [25:0] sec_cnt = 26'd0;
    reg [5:0]  timer   = 6'd60;
    wire sec_tick = (sec_cnt == ONE_SEC_MAX);
    
    always @(posedge clk or posedge rst) begin
        if (rst)
            sec_cnt <= 26'd0;
        else if (sec_tick)
            sec_cnt <= 26'd0;
        else
            sec_cnt <= sec_cnt + 26'd1;
    end
    
    always @(posedge clk or posedge rst) begin
        if (rst) begin
            state <= STATE_RED;
            timer <= 6'd60;
        end else if (sec_tick) begin
            if (timer == 6'd1) begin
                case (state)
                    STATE_RED: begin
                        state <= STATE_YELLOW;
                        timer <= 6'd5;
                    end
                    STATE_YELLOW: begin
                        state <= STATE_GREEN;
                        timer <= 6'd60;
                    end
                    default: begin 
                        state <= STATE_RED;
                        timer <= 6'd60;
                    end
                endcase
            end else begin
                timer <= timer - 6'd1;
            end
        end
    end
endmodule