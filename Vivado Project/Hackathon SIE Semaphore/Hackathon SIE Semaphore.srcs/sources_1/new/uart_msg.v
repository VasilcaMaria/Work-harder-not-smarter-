`timescale 1ns / 1ps
module uart_msg (
    input  wire       clk,
    input  wire       rst,
    input  wire       send_req,   
    input  wire [1:0] msg_type,   
    input  wire [3:0] tens,
    input  wire [3:0] ones,
    input  wire       tx_busy,
    output reg        tx_start,
    output reg  [7:0] tx_data
);
    
    localparam [22*8-1:0] STR_ROSU   = { "Setat manual la rosu",   8'h0D, 8'h0A };
    localparam [24*8-1:0] STR_GALBEN = { "Setat manual la galben", 8'h0D, 8'h0A };
    localparam [23*8-1:0] STR_VERDE  = { "Setat manual la verde",  8'h0D, 8'h0A };
    localparam [47*8-1:0] STR_AUTO   = { "Mai sunt 00 secunde pana se schimba semaforul", 8'h0D, 8'h0A };
    reg       sending      = 1'b0;
    reg [1:0] cur_type     = 2'd0;
    reg [3:0] cur_tens     = 4'd0;
    reg [3:0] cur_ones     = 4'd0;
    reg [5:0] char_idx     = 6'd0;
    reg [5:0] msg_len      = 6'd0;
    reg       wait_busy_lo = 1'b0;
    
    reg [7:0] next_char;
    always @(*) begin
        case (cur_type)
            2'd0: next_char = STR_ROSU[(21 - char_idx) * 8 +: 8];
            2'd1: next_char = STR_GALBEN[(23 - char_idx) * 8 +: 8];
            2'd2: next_char = STR_VERDE[(22 - char_idx) * 8 +: 8];
            default: begin
                if (char_idx == 6'd9)
                    next_char = 8'd48 + {4'd0, cur_tens}; 
                else if (char_idx == 6'd10)
                    next_char = 8'd48 + {4'd0, cur_ones}; 
                else
                    next_char = STR_AUTO[(46 - char_idx) * 8 +: 8];
            end
        endcase
    end
    always @(posedge clk or posedge rst) begin
        if (rst) begin
            sending      <= 1'b0;
            tx_start     <= 1'b0;
            tx_data      <= 8'd0;
            char_idx     <= 6'd0;
            wait_busy_lo <= 1'b0;
        end else begin
            tx_start <= 1'b0;
            if (!sending) begin
                if (send_req) begin
                    sending      <= 1'b1;
                    cur_type     <= msg_type;
                    cur_tens     <= tens;
                    cur_ones     <= ones;
                    char_idx     <= 6'd0;
                    wait_busy_lo <= 1'b0;
                    case (msg_type)
                        2'd0:    msg_len <= 6'd22;
                        2'd1:    msg_len <= 6'd24;
                        2'd2:    msg_len <= 6'd23;
                        default: msg_len <= 6'd47;
                    endcase
                end
            end else begin
                if (wait_busy_lo) begin
                    
                    if (!tx_busy)
                        wait_busy_lo <= 1'b0;
                end else if (!tx_busy) begin
                    if (char_idx < msg_len) begin
                        tx_data      <= next_char;
                        tx_start     <= 1'b1;
                        char_idx     <= char_idx + 6'd1;
                        wait_busy_lo <= 1'b1;
                    end else begin
                        sending <= 1'b0;
                    end
                end
            end
        end
    end
endmodule