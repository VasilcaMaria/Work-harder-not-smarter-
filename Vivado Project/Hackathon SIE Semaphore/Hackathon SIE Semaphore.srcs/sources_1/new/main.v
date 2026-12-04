`timescale 1ns / 1ps
module main(
    input  wire       CLK100MHZ,
    input  wire       BTNC,      
    output wire [3:0] VGA_R,
    output wire [3:0] VGA_G,
    output wire [3:0] VGA_B,
    output wire       VGA_HS,
    output wire       VGA_VS
);
    wire clk_40mhz;
    wire clk_locked;
    wire rst = ~clk_locked | BTNC;
    wire video_on;
    wire [10:0] pixel_x;
    wire [9:0]  pixel_y;
    wire [1:0]  sem_state;
    
    clk_wiz_0 clock_gen (
        .clk_in1  (CLK100MHZ),
        .clk_out1 (clk_40mhz),
        .locked   (clk_locked)
    );
    
    VGA_SYNC vga_ctrl (
        .clk      (clk_40mhz),
        .rst      (rst),
        .hsync    (VGA_HS),
        .vsync    (VGA_VS),
        .video_on (video_on),
        .pixel_x  (pixel_x),
        .pixel_y  (pixel_y)
    );
    
    semaphore_fsm sem_ctrl (
        .clk   (clk_40mhz),
        .rst   (rst),
        .state (sem_state)
    );
    
    reg [11:0] rgb;
    always @(*) begin
        if (!video_on)
            rgb = 12'h000;
        else case (sem_state)
            2'd0:    rgb = 12'hF00; 
            2'd1:    rgb = 12'hFF0; 
            default: rgb = 12'h0F0; 
        endcase
    end
    assign VGA_R = rgb[11:8];
    assign VGA_G = rgb[7:4];
    assign VGA_B = rgb[3:0];
endmodule